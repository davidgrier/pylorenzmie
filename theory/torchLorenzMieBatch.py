'''GPU-accelerated batched Lorenz-Mie scattering using PyTorch and Triton.

This module extends :class:`~pylorenzmie.theory.torchLorenzMie.TorchLorenzMie`
with a batched computation path that generates B holograms in a single Triton
kernel launch, which is substantially faster than calling
:meth:`~pylorenzmie.theory.torchLorenzMie.TorchLorenzMie.hologram` B times in a
loop.

Key components
--------------
_batch_lorenzmie_kernel
    Triton kernel — 2-D grid variant that handles N particles simultaneously.
TorchLorenzMieBatch
    Subclass of :class:`~pylorenzmie.theory.torchLorenzMie.TorchLorenzMie` that
    adds ``batch_hologram`` and ``batch_field`` for generating many
    holograms in a single GPU call.
'''

from typing import Any
import logging

import numpy as np
import torch
import triton
import triton.language as tl

from pylorenzmie.theory.torchLorenzMie import TorchLorenzMie

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)


@triton.jit
def _batch_lorenzmie_kernel(kx_ptr,        # [N, npts] float32, batch-major
                            ky_ptr,
                            kz_ptr,
                            a_re_ptr,               # [N, norders] float32
                            a_im_ptr,
                            b_re_ptr,               # [N, norders] float32
                            b_im_ptr,
                            norders: tl.constexpr,
                            e1_re_ptr,              # [N, npts] float32, output
                            e1_im_ptr,
                            e2_re_ptr,
                            e2_im_ptr,
                            e3_re_ptr,
                            e3_im_ptr,
                            npts,
                            bohren: tl.constexpr,
                            cartesian: tl.constexpr,
                            factored: tl.constexpr,
                            BLOCK: tl.constexpr):
    '''Triton kernel: batched Lorenz-Mie scattered field for N particles.

    Extends :func:`_lorenzmie_kernel` to a 2-D launch grid:
    axis-0 iterates over pixel blocks (``pid``), axis-1 over batch slots
    (``bid``).  Each program instance handles one particle's pixels
    independently, so all N particles run in parallel.

    Parameters
    ----------
    kx_ptr, ky_ptr, kz_ptr : pointer to float32[N*npts]
        Wavenumber-scaled displacements, stored batch-major (row ``b`` starts
        at offset ``b * npts``).
    a_re_ptr, a_im_ptr : pointer to float32[N*norders]
        Real/imaginary Mie ``a_n`` coefficients, stored batch-major.
    b_re_ptr, b_im_ptr : pointer to float32[N*norders]
        Real/imaginary Mie ``b_n`` coefficients, stored batch-major.
    norders : tl.constexpr int
        Number of Mie orders (compile-time constant shared across the batch).
    e1_re_ptr … e3_im_ptr : pointer to float32[N*npts]
        Output field buffers, stored batch-major.
    npts : int
        Number of pixels per particle.
    bohren : tl.constexpr bool
        Sign convention (see :func:`_lorenzmie_kernel`).
    cartesian : tl.constexpr bool
        Coordinate system for the output field.
    factored : tl.constexpr bool
        If True, the field is returned without the factor ``exp(i s k r)``
        (``s`` the sign of ``kz``) except for the part of its phase that does
        not cancel against the propagation phase (see
        :func:`_lorenzmie_kernel`).
    BLOCK : tl.constexpr int
        Pixel tile size per program instance.
    '''
    pid = tl.program_id(0)   # pixel-block index
    bid = tl.program_id(1)   # batch index

    base = bid * npts
    idx  = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < npts

    kx = tl.load(kx_ptr + base + idx, mask=mask, other=0.0)
    ky = tl.load(ky_ptr + base + idx, mask=mask, other=0.0)
    kz = -tl.load(kz_ptr + base + idx, mask=mask, other=0.0)

    krho      = tl.sqrt(kx*kx + ky*ky)
    kr        = tl.sqrt(krho*krho + kz*kz)
    # direction cosines from ratios, as in the Numba and Metal kernels; on
    # the axis (krho = 0) the azimuth is undefined and any value will do.
    # This avoids atan2, which exists only in the CUDA-specific libdevice.
    cos_theta = kz / kr
    sin_theta = krho / kr
    off_axis  = krho > 0.0
    cos_phi   = tl.where(off_axis, kx / krho, 1.0)
    sin_phi   = tl.where(off_axis, ky / krho, 0.0)
    # h_n^(1) for kz >= 0 and h_n^(2) for kz < 0 (the sign of Im of the
    # Riccati-Hankel function)
    sign_kz = tl.where(kz >= 0, 1.0, -1.0)
    # A Triton kernel keeps the statement form: bohren is a constexpr.
    if bohren:  # noqa: SIM108
        factor_im = sign_kz
    else:
        factor_im = -sign_kz

    # With ``factored`` the recurrence starts from xi_{-1} = 1 and
    # xi_0 = -i, and the field is multiplied at the end by exp(i phi) with
    # phi = factor_im k rho^2 / (kr + |kz|), the part of exp(i factor_im kr)
    # that does not cancel against the propagation phase.  The sine and
    # cosine of kr itself, an argument of hundreds of radians, would carry
    # an error of 1e-4 in single precision.  Otherwise the recurrence starts
    # from the Riccati-Bessel functions of kr, and the field is the raw one.
    if factored:
        xi_nm2_re = tl.full([BLOCK], 1.0, dtype=tl.float32)
        xi_nm2_im = tl.zeros([BLOCK], dtype=tl.float32)
        xi_nm1_re = tl.zeros([BLOCK], dtype=tl.float32)
        xi_nm1_im = -factor_im
    else:
        sinkr     = tl.sin(kr)
        coskr     = tl.cos(kr)
        xi_nm2_re = coskr
        xi_nm2_im = factor_im * sinkr
        xi_nm1_re = sinkr
        xi_nm1_im = -factor_im * coskr

    # The angular functions are recurred on u = 1 - cos(theta) and on
    # d_n = pi_n - pi_{n-1}: near the axis cos(theta) rounds to a float32
    # that has lost the angle, and the recurrence amplifies the error over
    # the many orders of a large sphere.
    u   = tl.where(kz > 0, krho * krho / (kr * (kr + kz)), 1.0 - cos_theta)
    d_n = tl.full([BLOCK], 1.0, dtype=tl.float32)
    pi_n = tl.full([BLOCK], 1.0, dtype=tl.float32)

    esr_re = tl.zeros([BLOCK], dtype=tl.float32)
    esr_im = tl.zeros([BLOCK], dtype=tl.float32)
    est_re = tl.zeros([BLOCK], dtype=tl.float32)
    est_im = tl.zeros([BLOCK], dtype=tl.float32)
    esp_re = tl.zeros([BLOCK], dtype=tl.float32)
    esp_im = tl.zeros([BLOCK], dtype=tl.float32)

    En_i_re = 1.0
    En_i_im = 0.0

    ab_base = bid * norders

    for n in range(1, norders):
        En_i_re, En_i_im = -En_i_im, En_i_re

        twisc = d_n - u * pi_n
        tau_n = (pi_n - d_n) - n * twisc

        c       = (2.0 * n - 1.0) / kr
        xi_n_re = c * xi_nm1_re - xi_nm2_re
        xi_n_im = c * xi_nm1_im - xi_nm2_im

        c2    = n / kr
        Dn_re = c2 * xi_n_re - xi_nm1_re
        Dn_im = c2 * xi_n_im - xi_nm1_im

        En_mag = (2.0 * n + 1.0) / (n * n + n)
        En_re  = En_i_re * En_mag
        En_im  = En_i_im * En_mag

        a_re = tl.load(a_re_ptr + ab_base + n)
        a_im = tl.load(a_im_ptr + ab_base + n)
        b_re = tl.load(b_re_ptr + ab_base + n)
        b_im = tl.load(b_im_ptr + ab_base + n)

        En_a_re = En_re * a_re - En_im * a_im
        En_a_im = En_re * a_im + En_im * a_re
        En_b_re = En_re * b_re - En_im * b_im
        En_b_im = En_re * b_im + En_im * b_re

        iEn_a_re = -En_a_im
        iEn_a_im =  En_a_re

        pi_xi_re  = pi_n  * xi_n_re
        pi_xi_im  = pi_n  * xi_n_im
        tau_xi_re = tau_n * xi_n_re
        tau_xi_im = tau_n * xi_n_im
        tau_Dn_re = tau_n * Dn_re
        tau_Dn_im = tau_n * Dn_im
        pi_Dn_re  = pi_n  * Dn_re
        pi_Dn_im  = pi_n  * Dn_im

        nn = n * n + n

        esr_re += iEn_a_re * nn * pi_xi_re - iEn_a_im * nn * pi_xi_im
        esr_im += iEn_a_re * nn * pi_xi_im + iEn_a_im * nn * pi_xi_re

        est_re += (iEn_a_re * tau_Dn_re - iEn_a_im * tau_Dn_im
                   - En_b_re * pi_xi_re + En_b_im * pi_xi_im)
        est_im += (iEn_a_re * tau_Dn_im + iEn_a_im * tau_Dn_re
                   - En_b_re * pi_xi_im - En_b_im * pi_xi_re)

        esp_re += (iEn_a_re * pi_Dn_re - iEn_a_im * pi_Dn_im
                   - En_b_re * tau_xi_re + En_b_im * tau_xi_im)
        esp_im += (iEn_a_re * pi_Dn_im + iEn_a_im * pi_Dn_re
                   - En_b_re * tau_xi_im - En_b_im * tau_xi_re)

        d_n  = (1.0 + 1.0 / n) * twisc - u * pi_n
        pi_n = pi_n + d_n

        xi_nm2_re, xi_nm1_re = xi_nm1_re, xi_n_re
        xi_nm2_im, xi_nm1_im = xi_nm1_im, xi_n_im

    inv_kr  = 1.0 / kr
    esr_re *= cos_phi * sin_theta * inv_kr * inv_kr
    esr_im *= cos_phi * sin_theta * inv_kr * inv_kr
    est_re *= cos_phi * inv_kr
    est_im *= cos_phi * inv_kr
    esp_re *= sin_phi * inv_kr
    esp_im *= sin_phi * inv_kr

    if factored:
        phase   = factor_im * krho * krho / (kr + tl.abs(kz))
        ph_re   = tl.cos(phase)
        ph_im   = tl.sin(phase)
        esr_re, esr_im = (esr_re * ph_re - esr_im * ph_im,
                          esr_re * ph_im + esr_im * ph_re)
        est_re, est_im = (est_re * ph_re - est_im * ph_im,
                          est_re * ph_im + est_im * ph_re)
        esp_re, esp_im = (esp_re * ph_re - esp_im * ph_im,
                          esp_re * ph_im + esp_im * ph_re)

    if cartesian:
        ec1_re = (esr_re * sin_theta * cos_phi
                  + est_re * cos_theta * cos_phi
                  - esp_re * sin_phi)
        ec1_im = (esr_im * sin_theta * cos_phi
                  + est_im * cos_theta * cos_phi
                  - esp_im * sin_phi)
        ec2_re = (esr_re * sin_theta * sin_phi
                  + est_re * cos_theta * sin_phi
                  + esp_re * cos_phi)
        ec2_im = (esr_im * sin_theta * sin_phi
                  + est_im * cos_theta * sin_phi
                  + esp_im * cos_phi)
        ec3_re = esr_re * cos_theta - est_re * sin_theta
        ec3_im = esr_im * cos_theta - est_im * sin_theta
        tl.store(e1_re_ptr + base + idx, ec1_re, mask=mask)
        tl.store(e1_im_ptr + base + idx, ec1_im, mask=mask)
        tl.store(e2_re_ptr + base + idx, ec2_re, mask=mask)
        tl.store(e2_im_ptr + base + idx, ec2_im, mask=mask)
        tl.store(e3_re_ptr + base + idx, ec3_re, mask=mask)
        tl.store(e3_im_ptr + base + idx, ec3_im, mask=mask)
    else:
        tl.store(e1_re_ptr + base + idx, esr_re, mask=mask)
        tl.store(e1_im_ptr + base + idx, esr_im, mask=mask)
        tl.store(e2_re_ptr + base + idx, est_re, mask=mask)
        tl.store(e2_im_ptr + base + idx, est_im, mask=mask)
        tl.store(e3_re_ptr + base + idx, esp_re, mask=mask)
        tl.store(e3_im_ptr + base + idx, esp_im, mask=mask)


class TorchLorenzMieBatch(TorchLorenzMie):
    '''Batched GPU-accelerated Lorenz-Mie hologram calculator.

    Extends :class:`~pylorenzmie.theory.torchLorenzMie.TorchLorenzMie` with a
    batched computation path that generates B holograms in a single Triton
    kernel launch.  All other behavior (single-hologram API, device selection,
    coordinate handling) is inherited unchanged.

    Additional methods
    ------------------
    batch_hologram(particle_lists)
        Generate B holograms at once and return ``[B, npts]`` intensities.
    batch_field(particle_lists)
        Compute B scattered fields as a ``[B, 3, npts]`` complex tensor.

    Examples
    --------
    ::

        from pylorenzmie.theory import Sphere, Instrument
        from pylorenzmie.theory.torchLorenzMieBatch import TorchLorenzMieBatch

        instrument = Instrument()
        coords = TorchLorenzMieBatch.meshgrid((201, 201))
        model = TorchLorenzMieBatch(coordinates=coords, instrument=instrument)
        holograms = model.batch_hologram(particle_lists)  # shape (B, 201*201)
    '''

    def _allocate(self) -> None:
        super()._allocate()
        self._batch_N = 0

    def _allocate_batch(self, N: int) -> None:
        '''Allocate [N, npts] output buffers for _batch_lorenzmie'''
        npts = self._coords.shape[1]
        self._batch_N      = N
        d_r, dev           = torch.float32, self._device
        self._blm_tri_e_re = torch.zeros(3, N, npts, dtype=d_r, device=dev)
        self._blm_tri_e_im = torch.zeros(3, N, npts, dtype=d_r, device=dev)

    def batch_hologram(self,
                       particle_lists: list,
                       cartesian: bool = True,
                       bohren: bool = True) -> np.ndarray:
        '''Generate B holograms simultaneously on the GPU.

        Parameters
        ----------
        particle_lists : list of list of Particle
            One list of particles per hologram. Lists may have different
            lengths — shorter lists are padded with zero-ab dummy particles.
        cartesian : bool
            If True (default), project field onto Cartesian coordinates.
        bohren : bool
            If True (default), use Bohren sign convention.

        Returns
        -------
        holograms : numpy.ndarray, shape (B, npts), dtype float64
            Hologram intensities for each of the B inputs.
        '''
        field = self.batch_field(particle_lists,
                                 cartesian=cartesian,
                                 bohren=bohren)
        # field: [B, 3, npts]
        field[:, 0, :] += 1.0 + 0j
        intensity = (field.real**2 + field.imag**2).sum(dim=1)
        return intensity.double().cpu().numpy()
        # → [B, npts]

    def batch_field(self,
                    particle_lists: list,
                    cartesian: bool = True,
                    bohren: bool = True) -> torch.Tensor:
        '''Compute B scattered fields simultaneously on the GPU.

        All B*P particles are flattened into a single batched lorenzmie()
        call. Holograms with fewer than P particles are padded with dummy
        particles whose ab coefficients are zero (no scattering).

        Parameters
        ----------
        particle_lists : list of list of Particle
            B lists of particles, one per hologram.
        cartesian : bool
            If True (default), project field onto Cartesian coordinates.
        bohren : bool
            If True (default), use Bohren sign convention.

        Returns
        -------
        field : torch.Tensor, shape (B, 3, npts), dtype complex64
            Total scattered field for each hologram.
        '''
        k = float(self.instrument.wavenumber())
        n_m = self.instrument.n_m
        wavelength = self.instrument.wavelength

        B = len(particle_lists)
        npts = self._coords.shape[1]
        P = max((len(pl) for pl in particle_lists), default=0)
        if B == 0 or P == 0:
            return torch.zeros(
                B, 3, npts, dtype=torch.complex64, device=self._device)

        all_abs = [[particle.ab(n_m, wavelength) for particle in plist]
                   for plist in particle_lists]
        norders = max(ab.shape[0] for plist_abs in all_abs for ab in plist_abs)

        # Build [B, P, norders, 2] and [B, P, 3] up front, then slice per slot.
        # Dummy particles (padding) have ab=0 so they contribute nothing.
        ab_all = torch.zeros(
            B, P, norders, 2, dtype=torch.complex64, device=self._device)
        r_p_all = torch.zeros(
            B, P, 3, dtype=torch.float32, device=self._device)
        # Padded slots keep z_p = 1 so kr and per-particle masks stay
        # finite at pixel (0, 0); their ab = 0 field is zero regardless.
        r_p_all[..., 2] = 1.

        for b, plist in enumerate(particle_lists):
            for p, particle in enumerate(plist):
                ab_np = all_abs[b][p]
                n = ab_np.shape[0]
                ab_all[b, p, :n] = torch.tensor(
                    ab_np, dtype=torch.complex64, device=self._device)
                r_p_all[b, p] = torch.tensor(particle.r_p + particle.r_0,
                                             dtype=torch.float32,
                                             device=self._device)

        field = torch.zeros(B,
                            3,
                            npts,
                            dtype=torch.complex64,
                            device=self._device)

        # Loop over particle slots rather than flattening all B*P at once.
        # Each iteration processes [B, npts] tensors instead of [B*P, npts],
        # keeping intermediate allocations P times smaller for cache use.
        #
        # Wrappers such as Aberrated modulate scattered_field() with a
        # per-particle phase mask; apply the same mask on the batch path.
        aberration = self._aberration
        for p in range(P):
            ab_p  = ab_all[:, p, :, :]   # [B, norders, 2] — view, no copy
            r_p_p = r_p_all[:, p, :]     # [B, 3]          — view, no copy

            dr  = self._coords.unsqueeze(0) - r_p_p.unsqueeze(-1)  # [B,3,npts]
            kdr = k * dr

            particle_field = self._batch_lorenzmie(
                ab_p, kdr, cartesian=cartesian, bohren=bohren, factored=True)
            particle_field = particle_field * self._residual_phase(
                r_p_p[:, 2], k, bohren)
            if aberration is not None:
                masks = [aberration(r) for r in r_p_p.cpu().numpy()]
                if not isinstance(masks[0], float):  # 1. if spherical == 0
                    mask = torch.stack(
                        [torch.as_tensor(m, device=self._device)
                         for m in masks]).to(torch.complex64)
                    particle_field = particle_field * mask.unsqueeze(1)
            field += particle_field

        return field

    def _residual_phase(self,
                        z_p: torch.Tensor,
                        k: float,
                        bohren: bool) -> torch.Tensor:
        '''Propagation phase that the kernel leaves out, for ``factored``.

        The kernel returns the field times ``exp(i s k (r - |z|))``; of the
        propagation phase ``exp(i s k r - i k z_p)`` what remains is
        ``exp(-i k z)`` of each pixel, or for ``bohren=False``
        ``exp(i k z) exp(-2 i k z_p)``, the second factor of each particle
        evaluated in double precision on the host.

        Parameters
        ----------
        z_p : torch.Tensor, shape (B,)
            Heights of the particles of the slot.
        k : float
            Wavenumber in the medium [radians/pixel].
        bohren : bool
            Sign convention.

        Returns
        -------
        phase : torch.Tensor, shape (B, 1, npts) or (1, 1, npts)
            Factor to multiply the field of shape (B, 3, npts) with.
        '''
        kz_pixel = k * self._coords[2]
        ones = torch.ones_like(kz_pixel)
        if bohren:
            return torch.polar(ones, -kz_pixel).reshape(1, 1, -1)
        scalar = torch.as_tensor(np.exp(-2j * k * z_p.cpu().double().numpy()),
                                 dtype=torch.complex64,
                                 device=self._device)
        return (scalar.reshape(-1, 1, 1)
                * torch.polar(ones, kz_pixel).reshape(1, 1, -1))

    def _batch_lorenzmie(self,
                         ab: torch.Tensor,
                         kdr: torch.Tensor,
                         cartesian: bool = True,
                         bohren: bool = True,
                         factored: bool = False) -> torch.Tensor:
        '''Batched lorenzmie computation via a 2-D Triton grid.

        Axis-0 iterates over pixel blocks, axis-1 over batch slots. The
        entire Mie series loop runs inside the kernel — no Python loop,
        no per-order kernel launches.

        Parameters
        ----------
        ab : torch.Tensor, shape (N, norders, 2), dtype complex64
            Mie scattering coefficients for all N particles.
        kdr : torch.Tensor, shape (N, 3, npts)
            Wavenumber-scaled displacements for all N particles.
        cartesian : bool
            If True (default), return field in Cartesian coordinates.
        bohren : bool
            If True (default), use Bohren sign convention.
        factored : bool
            If True, leave out the factor ``exp(i s k r)`` of the field
            except for the part of its phase that does not cancel against
            the propagation phase (see :meth:`_residual_phase`).
            Default: False.

        Returns
        -------
        field : torch.Tensor, shape (N, 3, npts), dtype complex64
            Complex scattered field for each particle.
        '''
        N       = kdr.shape[0]
        norders = ab.shape[1]
        npts    = kdr.shape[2]

        if self._batch_N != N:
            self._allocate_batch(N)

        a = ab[:, :, 0].contiguous()   # [N, norders] complex64
        b = ab[:, :, 1].contiguous()   # [N, norders] complex64

        e_re = self._blm_tri_e_re      # [3, N, npts] float32
        e_im = self._blm_tri_e_im      # [3, N, npts] float32

        BLOCK = 512
        grid  = (triton.cdiv(npts, BLOCK), N)
        _batch_lorenzmie_kernel[grid](kdr[:, 0, :].contiguous(),
                                      kdr[:, 1, :].contiguous(),
                                      kdr[:, 2, :].contiguous(),
                                      a.real.contiguous(),
                                      a.imag.contiguous(),
                                      b.real.contiguous(),
                                      b.imag.contiguous(),
                                      norders,
                                      e_re[0],
                                      e_im[0],
                                      e_re[1],
                                      e_im[1],
                                      e_re[2],
                                      e_im[2],
                                      npts,
                                      bohren=bohren,
                                      cartesian=cartesian,
                                      factored=factored,
                                      BLOCK=BLOCK)
        # [3, N, npts] → [N, 3, npts] to match the expected output shape
        return torch.complex(e_re, e_im).permute(1, 0, 2)

#---------------------------------------------------------------------------
#TESTS

    @classmethod
    def batch_example(cls,
                      show: bool = True,
                      save: bool = False,
                      filename: str | None = None,
                      **kwargs: Any) -> None:  # pragma: no cover

        '''Demonstrate batch_hologram() with four holograms'''
        import matplotlib.pyplot as plt
        from pylorenzmie.theory import Sphere, Instrument
        from time import perf_counter

        shape = (201, 201)
        coords = cls.meshgrid(shape)

        instrument = Instrument()
        instrument.magnification = 0.048
        instrument.wavelength = 0.447
        instrument.n_m = 1.340

        def sphere(x: float,
                   y: float,
                   z: float,
                   a_p: float,
                   n_p: float) -> Sphere:
            p = Sphere()
            p.r_p = [x, y, z]
            p.a_p = a_p
            p.n_p = n_p
            return p

        # Defined holograms
        particle_lists = [
            [sphere(100, 100, 200, 0.5, 1.45)],
            [sphere(80,  120, 300, 1.0, 1.40)],
            [sphere(150, 150, 200, 0.5, 1.45), sphere(100, 10, 250, 1., 1.45)],
            [sphere(60,  60,  200, 0.5, 1.45), sphere(140, 100, 250, 1, 1.45)],
        ]

        model = cls(coordinates=coords, instrument=instrument, **kwargs)

        start = perf_counter()
        batch_holos = model.batch_hologram(particle_lists)

        print(f'Time to calculate: {perf_counter()-start:.1e} s')

        start = perf_counter()
        batch_holos = model.batch_hologram(particle_lists)

        print(f'Second pass: {perf_counter()-start:.1e} s')

        fig, axes = plt.subplots(1, 4, figsize=(10, 3))
        for i, ax in enumerate(axes):
            ax.imshow(batch_holos[i].reshape(shape), cmap='gray')
            ax.axis('off')
        fig.suptitle(f'{cls.__name__}.batch_hologram()')
        plt.tight_layout()

        if save:
            fname = filename or f'{cls.__name__}_batch_example.png'
            plt.savefig(fname)
            print(f'Saved to {fname}')
        if show:
            plt.show()

