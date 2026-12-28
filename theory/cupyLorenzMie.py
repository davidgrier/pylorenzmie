'''Lorenz-Mie scattered field computed on an NVIDIA GPU with CuPy.

:class:`cupyLorenzMie` replaces the partial-wave sum of
:class:`~pylorenzmie.theory.LorenzMie.LorenzMie` with a CUDA kernel, in single
or double precision, and keeps the field on the GPU if asked to.  It needs the
``cupy`` package of the version of CUDA that is installed (``pip install
pylorenzmie[gpu]`` for CUDA 13, ``[gpu12]`` for CUDA 12) and raises
:exc:`ImportError` if it is missing.  It is used with
:class:`~pylorenzmie.analysis.cupyOptimizer.cupyOptimizer`, which keeps the
residual of a fit on the GPU.  The class attribute ``method`` is
``'cupy numpy'``.

For a GPU on Apple silicon, or for an AMD or Intel GPU, see
:class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie`.
'''

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any
import cmath

import cupy as cp
import numpy as np

from pylorenzmie.theory.LorenzMie import LorenzMie
from pylorenzmie.theory.Particle import Particle

# Steps of the finite differences of a hologram in single precision: those
# of torchLorenzMie, whose single-precision kernel has the same errors.  With
# them the Jacobian of a sphere of 0.5 to 3 um differs from one in double
# precision by 0.1% to 0.8%.
_SINGLE_PRECISION_STEPS: Mapping[str, float] = MappingProxyType({
    'x_p': 5e-2, 'y_p': 5e-2, 'z_p': 0.15,
    'a_p': 1e-4, 'n_p': 3e-5, 'k_p': 3e-5,
    't_s': 1e-4, 'n_s': 3e-5, 'k_s': 3e-5,
    'wavelength': 1e-5, 'magnification': 1e-6, 'n_m': 1e-4,
    'defocus': 1e-3, 'spherical': 1e-3, 'coma': 1e-4,
    'astigmatism': 1e-5, 'distortion': 1e-6, 'piston': 1e-4,
    'x_c': 3e-3, 'y_c': 3e-3})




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
        Default: False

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
    _ready: bool = False        # the buffers exist; see double_precision

    def __init__(self,
                 *args: Any,
                 double_precision: bool = False,
                 **kwargs: Any) -> None:
        self.double_precision = double_precision
        super().__init__(*args, **kwargs)
        self._ready = True

    @property
    def double_precision(self) -> bool:
        '''Whether the GPU calculation is in double precision.

        Single precision is faster on a consumer GPU, whose
        double-precision rate is low (ten times on a TITAN RTX), with an
        error of a hologram of about 6e-6 (3e-3 at worst, for a large
        sphere near the focal plane).  Setting it reallocates the buffers,
        and chooses ``diff_steps``: those that single precision resolves, or
        none in double precision.
        Default: False.
        '''
        return self._double_precision

    @double_precision.setter
    def double_precision(self, double_precision: bool) -> None:
        if double_precision:
            self.lorenzmie = self.culorenzmie()
            self.dtype = cp.float64
            self.ctype = cp.complex128
        else:
            self.lorenzmie = self.culorenzmief()
            self.dtype = cp.float32
            self.ctype = cp.complex64
        self._double_precision = bool(double_precision)
        self.diff_steps = (MappingProxyType({}) if double_precision
                           else _SINGLE_PRECISION_STEPS)
        if self._ready:     # the buffers have the other precision
            self._allocate()

    def _allocate(self) -> None:
        '''Allocate buffers for calculation'''
        shape = self.coordinates.shape
        self.buffer = cp.empty(shape, dtype=self.ctype)
        self.coords = cp.asarray(self.coordinates, self.dtype)
        self.threadsperblock = 32
        self.blockspergrid = ((shape[1] + (self.threadsperblock - 1)) //
                              self.threadsperblock)

    def hologram(self,
                 bohren: bool = True,
                 device: bool = False) -> cp.ndarray:
        '''Returns the hologram of the particle

        Returns
        -------
        hologram : cp.ndarray
            The hologram of the particle on the GPU

        Keywords
        --------
        bohren : bool
            If True, use Bohren's convention for the field.
            Default: True
        device : bool
            If True, return the hologram on the GPU.
            Default: False
        '''
        hologram = self._intensity(bohren)
        return hologram if device else hologram.get()

    def field(self,
              cartesian: bool = True,
              bohren: bool = True,
              device: bool = False) -> cp.ndarray:
        '''Returns the field scattered by a particle

        Keywords
        --------
        cartesian : bool
            If True, compute the field in cartesian coordinates.
            Default: True
        bohren : bool
            If True, use Bohren's convention for the field.
            Default: True
        device : bool
            If True, return the field on the GPU.  Otherwise return a
            NumPy array.
            Default: False

        Raises
        ------
        ValueError
            If ``cartesian`` is False for more than one particle.  The
            spherical components of each field refer to its own particle,
            so they cannot be added.
        '''
        field = super().field(cartesian=cartesian, bohren=bohren)
        return field if device else field.get()

    def _device_field(self, bohren: bool) -> cp.ndarray:
        return self.field(bohren=bohren, device=True)

    def _zeros(self) -> cp.ndarray:
        return cp.zeros(self.coordinates.shape, dtype=self.ctype)

    def _as_field(self, array: np.ndarray) -> cp.ndarray:
        return cp.asarray(array, dtype=self.ctype)

    def scattered_field(self,
                        particle: Particle,
                        cartesian: bool = True,
                        bohren: bool = True) -> cp.ndarray:
        '''Electric field scattered by a single particle.

        Parameters
        ----------
        particle : Particle
            The scattering particle.
        cartesian : bool
            If True (default), project the field onto Cartesian
            coordinates.
        bohren : bool
            If True (default), use +z along the propagation direction.

        Returns
        -------
        field : cupy.ndarray, shape (3, npts)
            Complex scattered field including the propagation phase
            ``exp(-i k z_p)``, on the GPU.  It is a buffer that the next
            call overwrites; copy it to keep it.
        '''
        self._require_x_polarization()
        k = self.dtype(self.instrument.wavenumber())
        ab = particle.ab(self.instrument.n_m, self.instrument.wavelength)
        a = cp.asarray(ab[:, 0], dtype=self.ctype)
        b = cp.asarray(ab[:, 1], dtype=self.ctype)
        r_p = (particle.r_p + particle.r_0).astype(self.dtype)
        # the kernel forms the phase of the field except for the part
        # that is constant: -2 k z_p if bohren is False
        offset = 0. if bohren else -2. * float(k) * float(r_p[2])
        phase = cmath.exp(1j * offset)
        args = (*self.coords, self.coords.shape[1], a, b, ab.shape[0],
                *r_p, k, self.dtype(phase.real), self.dtype(phase.imag),
                cartesian, bohren, *self.buffer)
        self.lorenzmie((self.blockspergrid,), (self.threadsperblock,), args)
        return self.buffer

    def culorenzmief(self) -> cp.RawKernel:
        '''Return CUDA kernel for single-precision field computation'''
        return cp.RawKernel(self._cudalorenzmie, 'lorenzmie')

    def culorenzmie(self) -> cp.RawKernel:
        '''Return CUDA kernel for double-precision field computation'''
        change = {'__sincosf(': 'sincos(',
                  'f(': '(',
                  '.f': '.',
                  'float': 'double',
                  'Float': 'Double'}
        code = self._cudalorenzmie
        for before, after in change.items():
            code = code.replace(before, after)
        return cp.RawKernel(code, 'lorenzmie')

    _cudalorenzmie = r'''
# include <cuComplex.h>

// avoid the overhead of cuC* macros.
static __device__ __inline__ cuFloatComplex cmul(const cuFloatComplex &a,
                                                 const cuFloatComplex &b) {
    return make_cuFloatComplex(a.x*b.x - a.y*b.y,
                               a.x*b.y + a.y*b.x);
}

static __device__ __inline__ cuFloatComplex cadd(const cuFloatComplex &a,
                                                 const cuFloatComplex &b) {
    return make_cuFloatComplex(a.x + b.x, a.y + b.y);
}

static __device__ __inline__ cuFloatComplex csub(const cuFloatComplex &a,
                                                 const cuFloatComplex &b) {
    return make_cuFloatComplex(a.x - b.x, a.y - b.y);
}

static __device__ __inline__ cuFloatComplex cdiv(const cuFloatComplex &a,
                                                 const cuFloatComplex &b) {
    // a/b = (a * conj(b)) / |b|^2
    float denom = b.x*b.x + b.y*b.y;
    return make_cuFloatComplex((a.x*b.x + a.y*b.y) / denom,
                               (a.y*b.x - a.x*b.y) / denom);
}

static __device__ __inline__ cuFloatComplex cscale(const float s,
                                                   const cuFloatComplex &a) {
    return make_cuFloatComplex(s*a.x, s*a.y);
}

// Two choices keep single precision accurate (the double precision kernel
// is made from this text by cupyLorenzMie.culorenzmie()).  (1) exp(i s k r)
// is factored out of the Riccati-Bessel recurrence, which starts from
// xi_{-1} = 1 and xi_0 = -i s, and the phase s k r - k z_p of the field is
// formed as s k rho^2 / (r + |z|) plus a term that is linear in the height
// of the pixel, without the cancellation of two large numbers; the sine
// and cosine of an argument of hundreds of radians would carry an error
// of 1e-4.  (2) The angular functions are recurred on u = 1 - cos(theta)
// and on d_n = pi_n - pi_{n-1}.  Near the axis cos(theta) rounds to a
// float that has lost the angle, and the recurrence amplifies that over
// the many orders of a large sphere.
//
// (phre, phim) is the part of the phase that the host supplies:
// exp(-2 i k z_p) if bohren is false, and 1 otherwise.
extern "C" __global__
void lorenzmie(const float * __restrict__ x,
               const float * __restrict__ y,
               const float * __restrict__ z,
               int length,
               const cuFloatComplex * __restrict__ a,
               const cuFloatComplex * __restrict__ b,
               int norders,
               float x_p, float y_p, float z_p, float k,
               float phre, float phim,
               bool cartesian, bool bohren,
               cuFloatComplex * __restrict__ e1,
               cuFloatComplex * __restrict__ e2,
               cuFloatComplex * __restrict__ e3) {

    // constant values reused by every thread
    const cuFloatComplex i = make_cuFloatComplex(0.f, 1.f);
    const cuFloatComplex hostphase = make_cuFloatComplex(phre, phim);

    // thread index and stride for strided loop
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (; idx < length; idx += stride) {
        // read coordinate values through __ldg so they may be cached
        const float zpix = __ldg(&z[idx]);
        float kx = k * (__ldg(&x[idx]) - x_p);
        float ky = k * (__ldg(&y[idx]) - y_p);
        float kz = -k * (zpix - z_p);

        float krho = hypotf(kx, ky);
        float kr = hypotf(krho, kz);
        float inv_kr = 1.f / kr;

        // direction cosines from ratios; on the axis the azimuth is
        // undefined and any value will do
        float costheta = kz * inv_kr;
        float sintheta = krho * inv_kr;
        float cosphi = 1.f, sinphi = 0.f;
        if (krho > 0.f) {
            cosphi = kx / krho;
            sinphi = ky / krho;
        }

        // sign of Im(factor) selects h_n^(1) (kz >= 0) or h_n^(2) (kz < 0)
        float s = (kz >= 0.f) ? 1.f : -1.f;
        if (!bohren) s = -s;

        // u = 1 - cos(theta), kept accurate near the axis
        float u = (kz > 0.f) ? krho*krho / (kr*(kr + kz)) : 1.f - costheta;

        cuFloatComplex xi_nm2 = make_cuFloatComplex(1.f, 0.f);
        cuFloatComplex xi_nm1 = make_cuFloatComplex(0.f, -s);
        cuFloatComplex xi_n, dn;

        float pi_n = 1.f;
        float d_n = 1.f;

        cuFloatComplex esr = make_cuFloatComplex(0.f, 0.f);
        cuFloatComplex est = make_cuFloatComplex(0.f, 0.f);
        cuFloatComplex esp = make_cuFloatComplex(0.f, 0.f);

        cuFloatComplex imagFactor = make_cuFloatComplex(1.f, 0.f);  // i^j

        #pragma unroll 8
        for (int j = 1; j < norders; ++j) {
            float n = (float) j;

            float twisc = d_n - u*pi_n;
            float tau_n = (pi_n - d_n) - n*twisc;

            xi_n = csub(cscale((2.f*n - 1.f)*inv_kr, xi_nm1), xi_nm2);
            dn = csub(cscale(n*inv_kr, xi_n), xi_nm1);

            imagFactor = cmul(imagFactor, i);
            cuFloatComplex en = cscale((2.f*n + 1.f) / (n*(n + 1.f)),
                                       imagFactor);

            cuFloatComplex ena = cmul(cmul(i, en), a[j]);
            cuFloatComplex enb = cmul(en, b[j]);
            cuFloatComplex pixi = cscale(pi_n, xi_n);
            cuFloatComplex tauxi = cscale(tau_n, xi_n);

            esr = cadd(esr, cscale(n*(n + 1.f), cmul(ena, pixi)));
            est = csub(cadd(est, cscale(tau_n, cmul(ena, dn))),
                       cmul(enb, pixi));
            esp = csub(cadd(esp, cscale(pi_n, cmul(ena, dn))),
                       cmul(enb, tauxi));

            // update recursion variables
            d_n = (1.f + 1.f/n)*twisc - u*pi_n;
            pi_n = pi_n + d_n;

            xi_nm2 = xi_nm1;
            xi_nm1 = xi_n;
        }

        esr = cscale(cosphi*sintheta*inv_kr*inv_kr, esr);
        est = cscale(cosphi*inv_kr, est);
        esp = cscale(sinphi*inv_kr, esp);

        // the phase s k r - k z_p of the field, less what the host supplies
        float sinph, cosph;
        sincosf(s*krho*krho / (kr + fabsf(kz)) +
                (bohren ? -k*zpix : k*zpix), &sinph, &cosph);
        cuFloatComplex phase = cmul(hostphase,
                                    make_cuFloatComplex(cosph, sinph));

        if (cartesian) {
            cuFloatComplex ecx = csub(cadd(cscale(sintheta*cosphi, esr),
                                           cscale(costheta*cosphi, est)),
                                      cscale(sinphi, esp));
            cuFloatComplex ecy = cadd(cscale(sintheta*sinphi, esr),
                                      cadd(cscale(costheta*sinphi, est),
                                           cscale(cosphi, esp)));
            cuFloatComplex ecz = csub(cscale(costheta, esr),
                                      cscale(sintheta, est));

            e1[idx] = cmul(ecx, phase);
            e2[idx] = cmul(ecy, phase);
            e3[idx] = cmul(ecz, phase);
        } else {
            e1[idx] = cmul(esr, phase);
            e2[idx] = cmul(est, phase);
            e3[idx] = cmul(esp, phase);
        }
    }
}
'''


if __name__ == '__main__':
    cupyLorenzMie.example(double_precision=False)
    cupyLorenzMie.example(double_precision=True)
