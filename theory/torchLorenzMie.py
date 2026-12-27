'''Compute scattered light field on a GPU with PyTorch.

Inherits LorenzMie numpy base class.  Two GPU back ends share one class:

* CUDA GPUs, and AMD GPUs through PyTorch's ROCm build (which also reports
  device type ``cuda``), and Intel GPUs (device type ``xpu``) run a Triton
  kernel (``_tritonkernel``);
* Apple GPUs run a Metal kernel through the MPS back end of PyTorch.

Both work in single precision.  Only CUDA (NVIDIA) and MPS (Apple) have been
tested; ROCm and XPU should work but have not been run.
'''

import cmath
import logging
import math
import warnings
from types import MappingProxyType
from typing import Any, Union

import numpy as np
import torch

from pylorenzmie.theory.LorenzMie import LorenzMie
from pylorenzmie.theory.Particle import Particle
from pylorenzmie.lib.lmtypes import Image

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


# Metal kernel: the same pointwise algorithm as numbaLorenzMie, one GPU
# thread per pixel.  The point-independent factors of the partial-wave sum
# arrive precomputed in one array of eight floats per order:
# Re/Im of an0 = an*(n*n+n), an, bn, then c2 = 2n-1 and c3 = 1+1/n.
# The pixel displacement is formed in the kernel from the coordinates and
# the particle position.
#
# Two choices keep single precision accurate.  (1) exp(i k r) is factored
# out of the Riccati-Bessel recurrence, which starts from xi_{-1} = 1 and
# xi_0 = -i, and the remaining phase k (r - z_p) is formed as
# k rho^2 / (r + z) without the cancellation of two large numbers; the
# sine and cosine of an argument of hundreds of radians would carry an
# error of 1e-4.  (2) The angular functions are recurred on u = 1 - cos(theta)
# and on d_n = pi_n - pi_{n-1}.  Near the axis cos(theta) rounds to a
# float32 that has lost the angle, and the recurrence amplifies that over
# the many orders of a large sphere (an error of up to 0.1 for a radius of
# 5 um); u keeps its relative precision.
_METAL_SOURCE = r'''
#include <metal_stdlib>
using namespace metal;

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}

kernel void lorenzmie(device const float* coords  [[buffer(0)]],  // (3, npts)
                      device const float* consts  [[buffer(1)]], // (n, 8)
                      device float2*      out     [[buffer(2)]],  // (3, npts)
                      constant uint&      npts    [[buffer(3)]],
                      constant uint&      norders [[buffer(4)]],
                      constant uint&      cart    [[buffer(5)]],
                      constant uint&      bohren  [[buffer(6)]],
                      constant float&     k       [[buffer(7)]],
                      constant float&     xp      [[buffer(8)]],
                      constant float&     yp      [[buffer(9)]],
                      constant float&     zp      [[buffer(10)]],
                      constant float&     phre    [[buffer(11)]],
                      constant float&     phim    [[buffer(12)]],
                      device float*       inten   [[buffer(13)]],  // (npts)
                      constant uint&      mode    [[buffer(14)]],
                      device const float* aberr   [[buffer(15)]],  // (8)
                      constant uint&      has_ab  [[buffer(16)]],
                      constant float&     nm      [[buffer(17)]],
                      constant float&     cpol    [[buffer(18)]],
                      constant float&     spol    [[buffer(19)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= npts) return;
    float kx = k * (coords[i] - xp);
    float ky = k * (coords[npts + i] - yp);
    float kz = -(k * (coords[2*npts + i] - zp));
    float krho = sqrt(kx*kx + ky*ky);
    float kr = sqrt(krho*krho + kz*kz);
    float inv_kr = 1.0f / kr;
    float cost = kz * inv_kr;
    float sint = krho * inv_kr;
    float cosp = 1.0f, sinp = 0.0f;
    if (krho > 0.0f) { cosp = kx / krho; sinp = ky / krho; }

    // sign of Im(factor) selects h_n^(1) (kz >= 0) or h_n^(2) (kz < 0)
    float s = (kz >= 0.0f) ? 1.0f : -1.0f;
    if (bohren == 0) s = -s;
    // xi_{-1} and xi_0 without the factor exp(i s kr), applied below
    float2 xm2 = float2(1.0f, 0.0f);
    float2 xm1 = float2(0.0f, -s);
    // u = 1 - cos(theta), kept accurate near the axis, and
    // d = pi_n - pi_{n-1}
    float u = (kz > 0.0f) ? krho * krho / (kr * (kr + kz)) : 1.0f - cost;
    float pin = 1.0f, d = 1.0f;
    float2 Er = float2(0.0f), Et = float2(0.0f), Ep = float2(0.0f);
    for (uint n = 1; n < norders; ++n) {
        device const float* c = consts + 8*n;
        float2 an0 = float2(c[0], c[1]);
        float2 an  = float2(c[2], c[3]);
        float2 bn  = float2(c[4], c[5]);
        float tw = d - u * pin;
        float tau = (pin - d) - float(n) * tw;
        float2 xn = c[6] * (xm1 * inv_kr) - xm2;
        float2 Dn = float(n) * (xn * inv_kr) - xm1;
        float2 Mt = pin * xn;
        float2 Mp = tau * xn;
        float2 Nt = tau * Dn;
        float2 Np = pin * Dn;
        Er += cmul(an0, Mt);
        Et += cmul(an, Nt) - cmul(bn, Mt);
        Ep += cmul(an, Np) - cmul(bn, Mp);
        d = c[7] * tw - u * pin;
        pin = pin + d;
        xm2 = xm1;
        xm1 = xn;
    }
    // the amplitudes depend on the azimuth from the polarization
    float cosa = cosp * cpol + sinp * spol;
    float sina = sinp * cpol - cosp * spol;
    Er *= cosa * sint * inv_kr * inv_kr;
    Et *= cosa * inv_kr;
    Ep *= sina * inv_kr;
    // the phase s k r - k z_p of the field, without the part of it that the
    // host supplies in (phre, phim): the piston, and for bohren == 0 also
    // -2 k z_p
    float phi = s * krho * krho / (kr + fabs(kz))
              + ((bohren != 0) ? -k : k) * coords[2*npts + i];
    float2 ph = cmul(float2(phre, phim),
                     float2(precise::cos(phi), precise::sin(phi)));
    if (has_ab != 0) {
        // Seidel aberration phase (Aberrated._aberration): defocus,
        // spherical, coma, astigmatism, distortion [wavelengths], then
        // the aberration center x_c, y_c [pixels], then the vacuum
        // wavelength [pixels]
        float dx = coords[i] - xp;
        float dy = coords[npts + i] - yp;
        float rsq = dx*dx + dy*dy;
        float u = rsq / (rsq + zp*zp);
        // ray coordinate eta = (d + rho)/scale; w = rho . (d + rho)
        float ex = (xp - aberr[5]) + dx;
        float ey = (yp - aberr[6]) + dy;
        float w = dx*ex + dy*ey;
        float R = sqrt(rsq + zp*zp);
        float scale = aberr[7];
        float phase = aberr[0] * (4.0f*M_PI_F*nm*nm) * u
                    + aberr[1] * (8.0f*M_PI_F*nm*nm*nm*nm) * u*u
                    + aberr[2] * (6.0f*M_PI_F*nm*nm*nm)
                      * rsq * w / (scale * R*R*R)
                    + aberr[3] * (4.0f*M_PI_F*nm*nm)
                      * w*w / (scale*R*scale*R)
                    + aberr[4] * (2.0f*M_PI_F*nm)
                      * (ex*ex + ey*ey) * w / (scale*scale*scale * R);
        ph = cmul(ph, float2(precise::cos(phase), precise::sin(phase)));
    }
    if (mode != 0) {
        // hologram of a single particle: |E|^2 + 2 Re(E.p) + 1 for the
        // polarization p, with no field written out
        float2 e0, e1, e2;
        if (cart != 0) {
            e0 = cmul(Er*sint*cosp + Et*cost*cosp - Ep*sinp, ph);
            e1 = cmul(Er*sint*sinp + Et*cost*sinp + Ep*cosp, ph);
            e2 = cmul(Er*cost - Et*sint, ph);
        } else {
            e0 = cmul(Er, ph); e1 = cmul(Et, ph); e2 = cmul(Ep, ph);
        }
        inten[i] = dot(e0, e0) + dot(e1, e1) + dot(e2, e2)
                 + 2.0f*(cpol*e0.x + spol*e1.x) + 1.0f;
        return;
    }
    if (cart != 0) {
        out[i]          = cmul(Er*sint*cosp + Et*cost*cosp - Ep*sinp, ph);
        out[npts + i]   = cmul(Er*sint*sinp + Et*cost*sinp + Ep*cosp, ph);
        out[2*npts + i] = cmul(Er*cost - Et*sint, ph);
    } else {
        out[i] = cmul(Er, ph);
        out[npts + i] = cmul(Et, ph);
        out[2*npts + i] = cmul(Ep, ph);
    }
}
'''

_metal_library = None


def _metal() -> Any:
    '''The compiled Metal library, built on first use.'''
    global _metal_library
    if _metal_library is None:
        _metal_library = torch.mps.compile_shader(_METAL_SOURCE)
    return _metal_library


def _partial_wave_table(ab: np.ndarray) -> np.ndarray:
    '''Point-independent factors of the partial-wave sum, shape (norders, 8).

    Folds the Mie coefficients together with the prefactors
    ``i**n (2n + 1) / (n (n + 1))`` of Bohren and Huffman (4.45), exactly as
    ``numbaLorenzMie`` does, and returns them as single-precision
    (Re, Im) pairs of ``an0``, ``an``, ``bn`` followed by ``c2`` and ``c3``.
    '''
    norders = ab.shape[0]
    n = np.arange(norders, dtype=np.float64)
    nn = np.maximum(n, 1.)
    En = (1.j ** np.arange(norders)) * (2. * n + 1.) / (nn * nn + nn)
    an = 1.j * En * ab[:, 0]
    bn = En * ab[:, 1]
    an0 = an * (n * n + n)
    table = np.stack([an0.real, an0.imag, an.real, an.imag,
                      bn.real, bn.imag, 2. * n - 1., 1. + 1. / nn], axis=1)
    return np.ascontiguousarray(table, dtype=np.float32)


_DEVICE_TYPES = ('cuda', 'xpu', 'mps')


def _available(kind: str) -> bool:
    if kind == 'cuda':
        return torch.cuda.is_available()
    if kind == 'xpu':
        return hasattr(torch, 'xpu') and torch.xpu.is_available()
    return torch.backends.mps.is_available()


def get_device(prefer: str | None = None) -> torch.device:
    '''Return a working GPU device, or raise RuntimeError.

    Parameters
    ----------
    prefer : str, optional
        ``'cuda'`` (NVIDIA, or AMD with the ROCm build of PyTorch),
        ``'xpu'`` (Intel) or ``'mps'`` (Apple) to require that device.
        By default the first available of CUDA, XPU and MPS is used.

    Returns
    -------
    device : torch.device
        A validated ``cuda``, ``xpu`` or ``mps`` device.

    Raises
    ------
    RuntimeError
        If no suitable GPU is available or it cannot be initialized.
    '''
    if prefer not in (None, *_DEVICE_TYPES):
        raise ValueError(f'prefer must be one of {_DEVICE_TYPES}, '
                         f'not {prefer!r}')
    for kind in _DEVICE_TYPES:
        if prefer in (None, kind) and _available(kind):
            try:
                torch.zeros(1, device=kind)
            except Exception as e:
                raise RuntimeError(f'{kind} device found but failed to '
                                   f'initialize: {e}') from e
            logger.info('Using %s acceleration', kind)
            return torch.device(kind)
    raise RuntimeError(
        'torchLorenzMie requires a CUDA, Intel (XPU) or Apple (MPS) GPU; '
        'none found. Use LorenzMie (NumPy) or numbaLorenzMie for CPU.')


class torchLorenzMie(LorenzMie):
    '''GPU-accelerated Lorenz-Mie hologram calculator.

    A single kernel runs the full Mie partial-wave sum on the GPU: a
    Triton kernel on a CUDA GPU, a Metal kernel on an Apple GPU (through
    PyTorch's MPS back end).  All other behavior (coordinate handling,
    multi-particle accumulation, properties interface) is inherited from
    :class:`~pylorenzmie.theory.LorenzMie.LorenzMie`.

    Parameters
    ----------
    device : torch.device or str, optional
        ``'cuda'``, ``'xpu'`` or ``'mps'``.  Default: the first GPU
        available in that order (see :func:`get_device`).

    Attributes
    ----------
    device : torch.device
        Compute device in use (``cuda``, ``xpu`` or ``mps``).

    Notes
    -----
    The calculation is done in single precision, because Apple GPUs have
    no double precision.  Compared with the double-precision NumPy
    calculator the hologram differs by less than 1e-6 for a sphere of 0.5 um
    radius at heights above 100 pixels, and by less than about 2e-4 for
    radii up to 5 um at heights above 200 pixels, far below camera noise
    (the Triton kernels of CUDA GPUs make the same choices).
    Closer to the focal plane the errors grow, to about 3e-3 for a sphere
    whose surface is within a radius of it.
    The returned hologram is a float64 NumPy array.  A fit differences it
    with the steps of ``diff_steps``, which single precision resolves.
    '''

    method: str = 'torch numpy'
    warpable: bool = False      # the field is formed on the device

    # Chosen against double precision for spheres of 0.3 to 3 um at heights
    # of 50 to 700 pixels (positions in pixels, radii in um).  The steps of
    # the radius, the index and the instrument are those that give the most
    # accurate derivative; fits converged better with steps of the position
    # five times the most accurate ones.
    diff_steps = MappingProxyType({
        'x_p': 5e-2, 'y_p': 5e-2, 'z_p': 0.15,
        'a_p': 1e-4, 'n_p': 3e-5, 'k_p': 3e-5,
        't_s': 1e-4, 'n_s': 3e-5, 'k_s': 3e-5,
        'wavelength': 1e-5, 'magnification': 1e-6, 'n_m': 1e-4,
        'defocus': 1e-3, 'spherical': 1e-3, 'coma': 1e-4,
        'astigmatism': 1e-5, 'distortion': 1e-6, 'piston': 1e-4,
        'x_c': 3e-3, 'y_c': 3e-3, 'polarization': 3e-2})

    def __init__(self,
                 *args: Any,
                 device: Union[torch.device, str, None] = None,
                 **kwargs: Any) -> None:
        if device is None:
            device = get_device()
        elif torch.device(device).type in _DEVICE_TYPES:
            device = get_device(torch.device(device).type)
        else:
            raise ValueError(f'Unsupported device {device!r}: '
                             "use 'cuda', 'xpu' or 'mps'")
        self._device = device
        super().__init__(*args, **kwargs)

    @property
    def device(self) -> torch.device:
        '''Compute device in use.'''
        return self._device

    def _as_field(self, array: np.ndarray) -> torch.Tensor:
        '''A complex array as a tensor of the device, in single precision:
        Apple GPUs have no complex128.'''
        return torch.as_tensor(array,
                               dtype=torch.complex64,
                               device=self._device)

    def _allocate(self) -> None:
        '''Allocate GPU tensors sized to the current coordinate grid.'''
        logger.debug('Allocating torch buffers')
        shape = self.coordinates.shape
        npts = shape[1]
        self._coords   = torch.tensor(self.coordinates,
                                      dtype=torch.float32,
                                      device=self._device).contiguous()
        if self._device.type == 'mps':
            self._metal_out = torch.zeros(
                shape, dtype=torch.complex64, device=self._device)
            self._metal_intensity = torch.zeros(
                npts, dtype=torch.float32, device=self._device)
            self._metal_table = None      # device copy of the Mie table
            self._metal_aberration = torch.zeros(
                8, dtype=torch.float32, device=self._device)
            self._host_tables = []        # see _scattered_field_metal
        self._tri_e_re = torch.zeros(
            3, npts, dtype=torch.float32, device=self._device)
        self._tri_e_im = torch.zeros(
            3, npts, dtype=torch.float32, device=self._device)

    def hologram(self,
                 bohren: bool = True,
                 device: bool = False) -> Union[Image, torch.Tensor]:
        '''Hologram of the particle at the current coordinates.

        Parameters
        ----------
        bohren : bool
            If True (default), use +z along the propagation direction.
            If False, flip the orientation of z.
        device : bool
            If True, return the hologram on the device, in single
            precision, without waiting for the device or copying it: a
            fit that stays on the device needs no more.  The tensor may be
            a buffer that the next call overwrites (on Apple GPUs), so use
            it, or copy it, before then.  Default: False.

        Returns
        -------
        hologram : numpy.ndarray or torch.Tensor, shape (npts,)
            Computed hologram intensity at each coordinate: a float64
            NumPy array, or with ``device=True`` a float32 tensor.
        '''
        # The fast path calls the kernel directly, so it must not be used
        # by a subclass that changes scattered_field() in any other way
        # than Aberrated, whose phase the Metal kernel applies itself
        scattered_field = type(self).scattered_field
        if (self._device.type == 'mps' and len(self.particle) == 1 and
                (scattered_field is torchLorenzMie.scattered_field or
                 getattr(scattered_field, '_kernel_aberration', False))):
            return self._hologram_metal(bohren, device)
        field = self.field(bohren=bohren)
        intensity = (field.real**2 + field.imag**2).sum(dim=0)
        polarization = float(self.instrument.polarization)
        reference = math.cos(polarization) * field[0].real
        if polarization:
            reference = reference + math.sin(polarization) * field[1].real
        hologram = intensity + 2.*reference + 1.
        if device:
            return hologram
        # float64 only on the host: Apple GPUs have no double precision
        result = hologram.cpu().double().numpy()
        self._release_host_tables()           # .cpu() has synchronized
        return result

    def scattered_field(self,
                        particle: 'Particle',
                        cartesian: bool = True,
                        bohren: bool = True) -> torch.Tensor:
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
        field : torch.Tensor, shape (3, npts), dtype complex64
            Complex scattered field including the propagation phase
            ``exp(-i k z_p)``.
        '''
        if self._device.type == 'mps':
            return self._scattered_field_metal(particle, cartesian, bohren)
        self._require_x_polarization()
        k = float(self.instrument.wavenumber())
        r_p = torch.tensor(
            particle.r_p + particle.r_0,
            dtype=torch.float32,
            device=self._device)
        ab = torch.tensor(
            particle.ab(self.instrument.n_m, self.instrument.wavelength),
            dtype=torch.complex64,
            device=self._device)
        kdr = k * (self._coords - r_p[:, None])
        # The kernel supplies the phase factor_im k r - k z_p of the field
        # except for the part that does not depend on the pixel: it is
        # given k z of the pixel, and the host adds -2 k z_p if bohren is
        # False (see the kernel).
        kz_pix = k * self._coords[2]
        field = self.lorenzmie(ab,
                               kdr,
                               cartesian=cartesian,
                               bohren=bohren,
                               phase_z=-kz_pix if bohren else kz_pix)
        if bohren:
            return field
        phase = torch.exp(torch.tensor(
            -2j * k * float(r_p[2]),
            dtype=torch.complex64,
            device=self._device))
        return field * phase

    def _hologram_metal(self,
                        bohren: bool,
                        device: bool = False) -> Union[Image, torch.Tensor]:
        '''Hologram of a single particle, intensity formed in the kernel.

        Saves writing out and re-reading the complex field and the
        half-dozen small operations that sum it, which dominate the time
        for the few thousand pixels of a masked fit.  On the device, the
        host tables of the queued copies stay alive until the next call
        synchronizes.
        '''
        self._release_host_tables()
        self._scattered_field_metal(self.particle[0],
                                    True,       # Cartesian
                                    bohren,
                                    intensity=True)
        if device:
            return self._metal_intensity
        result = self._metal_intensity.cpu().double().numpy()
        self._release_host_tables()           # .cpu() has synchronized
        return result

    @property
    def _aberrations_in_kernel(self) -> bool:
        '''True if the Metal kernel applies the aberration phase.'''
        return self._device.type == 'mps'

    def _aberration_coefficients(self) -> np.ndarray | None:
        '''Aberration coefficients for the kernel; None for no aberration.

        :func:`~pylorenzmie.theory.Aberrated` overrides this.
        '''
        return None

    def _release_host_tables(self) -> None:
        '''Free the host arrays of queued copies once the GPU is done.'''
        if self._device.type == 'mps' and self._host_tables:
            torch.mps.synchronize()
            self._host_tables.clear()

    def _scattered_field_metal(self,
                               particle: 'Particle',
                               cartesian: bool,
                               bohren: bool,
                               intensity: bool = False) -> torch.Tensor:
        '''Scattered field of one particle from the Metal kernel.

        The displacement of each pixel and the propagation phase are
        formed inside the kernel, so one small table of partial-wave
        factors is the only data sent to the GPU per particle.
        '''
        k = float(self.instrument.wavenumber())
        x, y, z = (float(c) for c in particle.r_p + particle.r_0)
        ab = particle.ab(self.instrument.n_m, self.instrument.wavelength)
        norders = ab.shape[0]
        # The table goes to a preallocated device buffer with a
        # non-blocking copy, which takes about a tenth of the time of a
        # blocking one.  The GPU reads the host array after the copy is
        # queued, so it is kept alive until the next synchronization
        # (end of hologram(), or start of field()).  Copies and kernels
        # run in order, so particles can share the device buffer.
        host = _partial_wave_table(ab)
        self._host_tables.append(host)
        table = self._metal_table
        if table is None or table.shape[0] < norders:
            table = torch.zeros(max(norders, 128),
                                8,
                                dtype=torch.float32,
                                device=self._device)
            self._metal_table = table
        table[:norders].copy_(torch.from_numpy(host), non_blocking=True)
        # the piston is a constant phase of the scattered field; the host
        # supplies it, and the kernel the phase that depends on the pixel
        # the kernel adds the rest of the propagation phase
        offset = 0. if bohren else -2. * k * z
        phase = cmath.exp(1j * (2.*np.pi*self.piston + offset))
        coefficients = self._aberration_coefficients()
        if coefficients is not None:
            self._metal_aberration.copy_(
                torch.from_numpy(coefficients.astype(np.float32)),
                non_blocking=True)
            self._host_tables.append(coefficients)
        out = self._metal_out
        npts = self._coords.shape[1]
        polarization = float(self.instrument.polarization)
        _metal().lorenzmie(self._coords,
                           table,
                           torch.view_as_real(out),
                           npts,
                           norders,
                           int(cartesian),
                           int(bohren),
                           k,
                           x,
                           y,
                           z,
                           phase.real,
                           phase.imag,
                           self._metal_intensity,
                           int(intensity),
                           self._metal_aberration,
                           int(coefficients is not None),
                           float(self.instrument.n_m),
                           math.cos(polarization),
                           math.sin(polarization),
                           threads=npts)
        return out

    def field(self,
              cartesian: bool = True,
              bohren: bool = True) -> torch.Tensor:
        '''Electric field scattered by the particle(s).

        Parameters
        ----------
        cartesian : bool
            If True (default), project the field onto Cartesian
            coordinates. If False, return the field in spherical
            polar coordinates.
        bohren : bool
            If True (default), use +z along the propagation direction.
            If False, flip the orientation of z.

        Returns
        -------
        field : torch.Tensor, shape (3, npts), dtype complex64
            Complex electric field scattered by the particle(s), in a
            tensor that later calls do not change.

        Raises
        ------
        ValueError
            If ``cartesian`` is False for more than one particle.  The
            spherical components of each field refer to its own particle,
            so they cannot be added.
        '''
        self._check_components(cartesian)
        self._release_host_tables()
        field = torch.zeros(self.coordinates.shape,
                            dtype=torch.complex64,
                            device=self._device)
        for particle in self.particle:
            field += self.scattered_field(particle,
                                          cartesian=cartesian,
                                          bohren=bohren)
        return field

    def lorenzmie(self,
                  ab: torch.Tensor,
                  kdr: torch.Tensor,
                  cartesian: bool = True,
                  bohren: bool = True,
                  phase_z: Union[torch.Tensor, None] = None
                  ) -> torch.Tensor:
        '''Scattered field for given Mie coefficients and geometry.

        Parameters
        ----------
        ab : torch.Tensor, shape (norders, 2), dtype complex64
            Mie scattering coefficients.
        kdr : torch.Tensor, shape (3, npts)
            Wavenumber-scaled displacement from particle to each
            coordinate point.
        cartesian : bool
            If True, return field projected onto Cartesian coordinates.
            Default: True.
        bohren : bool
            If True, use sign convention from Bohren and Huffman.
            Default: True.
        phase_z : torch.Tensor, shape (npts,), optional
            The part of the phase of the field that is linear in the
            height of the pixel, ``-k z`` (``k z`` if `bohren` is False),
            which a caller forms from the coordinates, because ``kdr``
            has lost it to rounding.  The default is the one that follows
            from ``kdr``, ``-kdr[2]`` (``kdr[2]``), which leaves the field
            as it would be for a particle at ``z_p = 0``, without the
            factor ``exp(-i k z_p)``.

        Returns
        -------
        field : torch.Tensor, shape (3, npts), dtype complex64
            Complex scattered field at each coordinate.
        '''
        if self._device.type == 'mps':
            raise NotImplementedError(
                'lorenzmie() takes precomputed displacements and is '
                'implemented for Triton devices only; on Apple GPUs use '
                'scattered_field(), hologram() or field()')
        import triton
        from pylorenzmie.theory._tritonkernel import _lorenzmie_kernel

        norders = ab.shape[0]
        npts    = kdr.shape[1]

        a = ab[:, 0].contiguous()
        b = ab[:, 1].contiguous()
        if phase_z is None:
            phase_z = -kdr[2] if bohren else kdr[2]

        BLOCK = 512
        grid  = (triton.cdiv(npts, BLOCK),)
        _lorenzmie_kernel[grid](kdr[0].contiguous(),
                                kdr[1].contiguous(),
                                kdr[2].contiguous(),
                                phase_z.contiguous(),
                                a.real.contiguous(),
                                a.imag.contiguous(),
                                b.real.contiguous(),
                                b.imag.contiguous(),
                                norders,
                                self._tri_e_re[0],
                                self._tri_e_im[0],
                                self._tri_e_re[1],
                                self._tri_e_im[1],
                                self._tri_e_re[2],
                                self._tri_e_im[2],
                                npts,
                                bohren=bohren,
                                cartesian=cartesian,
                                BLOCK=BLOCK)
        return torch.complex(self._tri_e_re, self._tri_e_im)


def __getattr__(name: str) -> Any:
    '''The old name of the class, with a warning.'''
    if name == 'TorchLorenzMie':
        warnings.warn('TorchLorenzMie is now torchLorenzMie, and the old name '
                      'will be removed',
                      DeprecationWarning,
                      stacklevel=2)
        return torchLorenzMie
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


if __name__ == '__main__':  # pragma: no cover
    torchLorenzMie.example()
