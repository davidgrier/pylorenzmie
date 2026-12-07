'''Lorenz-Mie scattered field computed on an NVIDIA GPU with CuPy.

:class:`cupyLorenzMie` replaces the partial-wave sum of
:class:`~pylorenzmie.theory.LorenzMie.LorenzMie` with a CUDA kernel, in single
or double precision, and keeps the field on the GPU if asked to.  It needs the
``cupy`` package for a CUDA 12 GPU (``pip install pylorenzmie[gpu]``) and
raises :exc:`ImportError` if it is missing.  It is used with
:class:`~pylorenzmie.analysis.cupyOptimizer.cupyOptimizer`, which keeps the
residual of a fit on the GPU.  The class attribute ``method`` is
``'cupy numpy'``.

For a GPU on Apple silicon, or for an AMD or Intel GPU, see
:class:`~pylorenzmie.theory.torchLorenzMie.TorchLorenzMie`.
'''

from typing import Any
import logging

import cupy as cp
import numpy as np

from pylorenzmie.theory.LorenzMie import LorenzMie


logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


def _partial_wave_factors(ab: np.ndarray
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''Mie coefficients folded with the prefactors of the partial-wave sum.

    Parameters
    ----------
    ab : numpy.ndarray, shape (norders, 2)
        Mie coefficients ``a_n`` and ``b_n``.

    Returns
    -------
    an0, an, bn : numpy.ndarray, shape (norders,), complex
        ``i En a_n n (n + 1)``, ``i En a_n`` and ``En b_n``, with
        ``En = i^n (2n + 1) / (n (n + 1))`` (Bohren and Huffman 4.45).
    '''
    norders = ab.shape[0]
    n = np.arange(norders, dtype=np.float64)
    nn = np.maximum(n, 1.)
    En = (1.j ** np.arange(norders)) * (2. * n + 1.) / (nn * nn + nn)
    an = 1.j * En * ab[:, 0]
    return an * (n * n + n), an, En * ab[:, 1]


class cupyLorenzMie(LorenzMie):
    '''
    Compute scattered light field with CUDA acceleration.

    ...

    Inherits
    --------
    pylorenzmie.theory.LorenzMie

    Properties
    ----------
    double_precision : bool
        If True, perform GPU calculations in double precision.
        Default: True

    Methods
    -------
    field(cartesian=True, bohren=True, gpu=False)
        Returns the complex-valued field at each of the coordinates.

        gpu : bool
            If True, return gpu variable for field.
            Default [False]: return cpu field

    '''

    method: str = 'cupy numpy'
    fork_safe: bool = False     # the device holds its memory
    warpable: bool = False      # the field is formed on the device

    def __init__(self,
                 *args: Any,
                 double_precision: bool = True,
                 **kwargs: Any) -> None:
        self.double_precision = double_precision
        super().__init__(*args, **kwargs)

    @property
    def double_precision(self) -> bool:
        return self._double_precision

    @double_precision.setter
    def double_precision(self, double_precision: bool) -> None:
        if double_precision:
            try:
                self.lorenzmie = self.culorenzmie()
                self.dtype = cp.float64
                self.ctype = cp.complex128
            except cp.cuda.runtime.CUDARuntimeError:
                logger.warning('GPU not capable of double precision. '
                               'Falling back to single precision.')
                double_precision = False
        if not double_precision:
            self.lorenzmie = self.culorenzmief()
            self.dtype = cp.float32
            self.ctype = cp.complex64
        self._double_precision = double_precision

    def _allocate(self) -> None:
        '''Allocate buffers for calculation'''
        shape = self.coordinates.shape
        self._field = cp.empty(shape, dtype=self.ctype)
        self.buffer = cp.empty(shape, dtype=self.ctype)
        self.coords = cp.asarray(self.coordinates, self.dtype)
        self.threadsperblock = 32
        self.blockspergrid = ((shape[1] + (self.threadsperblock - 1)) //
                              self.threadsperblock)

    def hologram(self,
                 cartesian: bool = True,
                 bohren: bool = True,
                 device: bool = False) -> cp.ndarray:
        '''Returns the hologram of the particle

        Returns
        -------
        hologram : cp.ndarray
            The hologram of the particle on the GPU

        Keywords
        --------
        cartesian : bool
            If True, compute the field in cartesian coordinates.
            Default: True
        bohren : bool
            If True, use Bohren's convention for the field.
            Default: True
        '''
        field = self.field(cartesian=cartesian, bohren=bohren, device=True)
        field[0, :] += 1.
        hologram = cp.sum(field.real**2 + field.imag**2, axis=0)
        return hologram if device else hologram.get()

    def field(self,
              cartesian: bool = True,
              bohren: bool = True,
              device: bool = False) -> cp.ndarray:
        '''Returns the field scattered by a particle'''
        k = self.dtype(self.instrument.wavenumber())
        n_m = self.instrument.n_m
        wavelength = self.instrument.wavelength
        self._field.fill(0.+0.j)
        # Wrappers such as Aberrated modulate scattered_field() with a
        # per-particle phase mask; this field() bypasses scattered_field(),
        # so apply the same mask to each particle's contribution here.
        aberration = self._aberration
        for particle in self.particle:
            ab = particle.ab(n_m, wavelength)
            an0, an, bn = (cp.asarray(q, dtype=self.ctype)
                           for q in _partial_wave_factors(ab))
            r_p = (particle.r_p + particle.r_0).astype(self.dtype)
            grid = (self.blockspergrid,)
            block = (self.threadsperblock,)
            args = (*self.coords, self.coords.shape[1], an0, an, bn,
                    ab.shape[0], *r_p, k, cartesian, bohren, *self.buffer)
            self.lorenzmie(grid, block, args)
            if aberration is not None:
                mask = aberration(r_p)
                if not isinstance(mask, float):  # 1. if spherical == 0
                    self.buffer *= cp.asarray(mask, dtype=self.ctype)
            self._field += self.buffer
        return self._field if device else self._field.get()

    def culorenzmief(self) -> cp.RawKernel:
        '''Return CUDA kernel for single-precision field computation'''
        return cp.RawKernel(self._single + self._cudalorenzmie, 'lorenzmie')

    def culorenzmie(self) -> cp.RawKernel:
        '''Return CUDA kernel for double-precision field computation'''
        return cp.RawKernel(self._double + self._cudalorenzmie, 'lorenzmie')

    # The kernel is written once, for ``REAL`` and ``COMPLEX``; these
    # definitions choose the precision.
    _single = '''
# include <cuComplex.h>
# define REAL float
# define COMPLEX cuFloatComplex
# define make_complex make_cuFloatComplex
'''
    _double = '''
# include <cuComplex.h>
# define REAL double
# define COMPLEX cuDoubleComplex
# define make_complex make_cuDoubleComplex
'''

    _cudalorenzmie = r'''
// Partial-wave constants arrive folded with the prefactors of the sum:
// an0 = i^n (2n+1)/(n(n+1)) * i a_n * n(n+1), an = i En a_n, bn = En b_n.
//
// Two choices keep single precision accurate.  (1) The recurrence of the
// Riccati-Bessel functions starts from xi_{-1} = 1 and xi_0 = -i, with the
// factor exp(i s k r) taken out; what remains of the phase of the field,
// s k rho^2 / (r + |z|) - k z_pixel (for bohren; see below for the other
// sign), is formed without the cancellation of two large numbers.  The sine
// and cosine of an argument of hundreds of radians would carry an error of
// 1e-4.  (2) The angular functions are recurred on u = 1 - cos(theta) and
// on d_n = pi_n - pi_{n-1}: near the axis cos(theta) rounds to a number that
// has lost the angle, and the recurrence amplifies that over the many
// orders of a large sphere.
extern "C" __global__
void lorenzmie(const REAL * __restrict__ x,
               const REAL * __restrict__ y,
               const REAL * __restrict__ z,
               int length,
               const COMPLEX * __restrict__ an0,
               const COMPLEX * __restrict__ an,
               const COMPLEX * __restrict__ bn,
               int norders,
               REAL x_p, REAL y_p, REAL z_p, REAL k,
               bool bohren, bool cartesian,
               COMPLEX * __restrict__ e1,
               COMPLEX * __restrict__ e2,
               COMPLEX * __restrict__ e3) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (; idx < length; idx += stride) {
        const REAL zpix = __ldg(&z[idx]);
        REAL kx = k * (__ldg(&x[idx]) - x_p);
        REAL ky = k * (__ldg(&y[idx]) - y_p);
        REAL kz = -k * (zpix - z_p);

        REAL krho = hypot(kx, ky);
        REAL kr = hypot(krho, kz);
        REAL inv_kr = 1 / kr;
        REAL cost = kz * inv_kr;
        REAL sint = krho * inv_kr;
        REAL cosp = 1;
        REAL sinp = 0;
        if (krho > 0) {
            cosp = kx / krho;
            sinp = ky / krho;
        }

        // h_n^(1) for kz >= 0 and h_n^(2) for kz < 0, reversed by bohren
        REAL s = (kz >= 0) ? 1 : -1;
        if (!bohren) s = -s;

        REAL x2r = 1;
        REAL x2i = 0;
        REAL x1r = 0;
        REAL x1i = -s;

        // u = 1 - cos(theta), accurate near the axis, and d = pi_n - pi_{n-1}
        REAL u = (kz > 0) ? krho * krho / (kr * (kr + kz)) : 1 - cost;
        REAL d = 1;
        REAL p = 1;

        REAL err = 0, eri = 0;
        REAL etr = 0, eti = 0;
        REAL epr = 0, epi = 0;

        #pragma unroll 8
        for (int j = 1; j < norders; ++j) {
            REAL n = (REAL)j;
            REAL tw = d - u * p;
            REAL tau = (p - d) - n * tw;

            REAL c2 = (2 * n - 1) * inv_kr;
            REAL xnr = c2 * x1r - x2r;
            REAL xni = c2 * x1i - x2i;
            REAL cn = n * inv_kr;
            REAL dnr = cn * xnr - x1r;
            REAL dni = cn * xni - x1i;

            REAL mtr = p * xnr, mti = p * xni;
            REAL mpr = tau * xnr, mpi = tau * xni;
            REAL ntr = tau * dnr, nti = tau * dni;
            REAL npr = p * dnr, npi = p * dni;

            COMPLEX a0 = an0[j];
            COMPLEX aj = an[j];
            COMPLEX bj = bn[j];

            err += a0.x * mtr - a0.y * mti;
            eri += a0.x * mti + a0.y * mtr;
            etr += aj.x * ntr - aj.y * nti - (bj.x * mtr - bj.y * mti);
            eti += aj.x * nti + aj.y * ntr - (bj.x * mti + bj.y * mtr);
            epr += aj.x * npr - aj.y * npi - (bj.x * mpr - bj.y * mpi);
            epi += aj.x * npi + aj.y * npr - (bj.x * mpi + bj.y * mpr);

            d = (1 + 1 / n) * tw - u * p;
            p = p + d;
            x2r = x1r;
            x2i = x1i;
            x1r = xnr;
            x1i = xni;
        }

        REAL gr = cosp * sint * inv_kr * inv_kr;
        REAL gt = cosp * inv_kr;
        REAL gp = sinp * inv_kr;
        err *= gr;  eri *= gr;
        etr *= gt;  eti *= gt;
        epr *= gp;  epi *= gp;

        // The field times exp(i s k r - i k z_p) is the factored field times
        // exp(i phase), where the host supplies nothing: for bohren the rest
        // is -k z_pixel, otherwise k z_pixel - 2 k z_p.
        REAL phase = s * krho * krho / (kr + fabs(kz))
                    + (bohren ? -k * zpix : k * zpix - 2 * k * z_p);
        REAL sa, ca;
        sincos(phase, &sa, &ca);
        REAL tr = err * ca - eri * sa;
        REAL ti = err * sa + eri * ca;
        err = tr;  eri = ti;
        tr = etr * ca - eti * sa;
        ti = etr * sa + eti * ca;
        etr = tr;  eti = ti;
        tr = epr * ca - epi * sa;
        ti = epr * sa + epi * ca;
        epr = tr;  epi = ti;

        if (cartesian) {
            e1[idx] = make_complex(
                err * sint * cosp + etr * cost * cosp - epr * sinp,
                eri * sint * cosp + eti * cost * cosp - epi * sinp);
            e2[idx] = make_complex(
                err * sint * sinp + etr * cost * sinp + epr * cosp,
                eri * sint * sinp + eti * cost * sinp + epi * cosp);
            e3[idx] = make_complex(err * cost - etr * sint,
                                          eri * cost - eti * sint);
        } else {
            e1[idx] = make_complex(err, eri);
            e2[idx] = make_complex(etr, eti);
            e3[idx] = make_complex(epr, epi);
        }
    }
}
'''


if __name__ == '__main__':
    cupyLorenzMie.example(double_precision=True)
