'''Lorenz-Mie scattered field and hologram computed with Numba.

Provides :class:`numbaLorenzMie`, a drop-in replacement for
:class:`~pylorenzmie.theory.LorenzMie.LorenzMie` whose partial-wave sum is
compiled to machine code and evaluated on all of the processor's cores.  It
agrees with the NumPy calculator to about 1e-13 (relative) and is about four
times faster than it on one thread and ten to twenty times faster with
threads, which makes it the calculator of choice for fitting on a CPU.  It is
what ``pylorenzmie.theory.LorenzMie`` refers to when Numba is installed (see
the environment variable ``PYLORENZMIE_BACKEND`` to choose another one).

The kernel carries each pixel through the Riccati-Bessel and Legendre upward
recurrences with scalar variables, folds the Mie coefficients together with the
prefactors of the partial-wave sum once per call, and obtains the direction
cosines from ratios instead of trigonometric functions.  Nothing is allocated
inside the loop over pixels, so the loop can run in parallel.  The hologram of
a single particle comes from a second kernel, which goes from the coordinates
to the intensity without an array of the field in between, and applies the
phase of the aberrations of a model made by
:func:`~pylorenzmie.theory.Aberrated.Aberrated`.

Requires the ``numba`` package (``pip install pylorenzmie[numba]``) and raises
:exc:`ImportError` if it is missing.  The first call in a new installation
compiles the kernels, which takes about a second; they are cached on disk, so
later sessions start in about 0.15 s.

The threads can be switched off, and the behavior inside worker processes and
with several Python threads is described in the documentation of
:class:`numbaLorenzMie`.
'''

from collections.abc import Callable
import math
import os
import threading

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from pylorenzmie.lib.lmtypes import (Coefficients, Coordinates, Field,
                                     Image)
from pylorenzmie.theory.LorenzMie import LorenzMie

Reals = NDArray[np.float64]
Complexes = NDArray[np.complex128]
#: ``kernel(kdr, an0, an, bn, c2, c3, cosψ, sinψ, out, cartesian, bohren)``
Kernel = Callable[[Reals, Complexes, Complexes, Complexes, Reals, Reals,
                   float, float, Complexes, bool, bool], None]
#: ``kernel(coordinates, r_p, k, phase, seidel, an0, an, bn, c2, c3, cosψ,
#: sinψ, out, bohren)``
IntensityKernel = Callable[[Reals, Reals, float, complex, Reals, Complexes,
                            Complexes, Complexes, Reals, Reals, float, float,
                            Reals, bool],
                           None]


def _partial_wave_constants(ab: Coefficients
                            ) -> tuple[Complexes, Complexes, Complexes,
                                       Reals, Reals]:
    '''Coefficients of the partial-wave sum that do not depend on the point.

    The Mie coefficients are folded together with the prefactors
    ``i**n (2n + 1) / (n (n + 1))`` of Bohren and Huffman (4.45), so that
    the loop over points needs no divisions and no complex prefactor
    recurrences.
    '''
    norders = ab.shape[0]
    n = np.arange(norders, dtype=np.float64)
    nn = np.maximum(n, 1.)
    En = (1.j ** np.arange(norders)) * (2. * n + 1.) / (nn * nn + nn)
    an = 1.j * En * ab[:, 0]
    bn = En * ab[:, 1]
    return (np.ascontiguousarray(an * (n * n + n)),     # multiplies Ne1n[0]
            np.ascontiguousarray(an),
            np.ascontiguousarray(bn),
            np.ascontiguousarray(2. * n - 1.),
            np.ascontiguousarray(1. + 1. / nn))


# error_model='numpy': a division by zero gives inf or NaN, as in the NumPy
# implementation, instead of raising ZeroDivisionError
@njit(fastmath=True, cache=True, error_model='numpy')
def _point(kx: float,
           ky: float,
           kz: float,
           an0: Complexes,
           an: Complexes,
           bn: Complexes,
           c2: Reals,
           c3: Reals,
           cosψ: float,
           sinψ: float,
           bohren: bool) -> tuple[complex, complex, complex,
                                  float, float, float, float]:
    '''Scattered field at one point, in spherical coordinates.

    The point is carried through the Riccati-Bessel and Legendre upward
    recurrences with scalar variables, and nothing is allocated, so the
    kernels can call this in a parallel loop.  The light is polarized along
    ``(cosψ, sinψ)`` in the image plane.

    Returns
    -------
    Er, Eθ, Eφ : complex
        Components of the field.
    cosθ, sinθ, cosφ, sinφ : float
        Direction of the point from the particle.
    '''
    # GEOMETRY
    # Illumination propagates along -z, so a particle above the
    # focal plane (z > 0) produces a diverging wave: flip kz.
    kz = -kz
    kρ = np.sqrt(kx * kx + ky * ky)
    kr = np.sqrt(kρ * kρ + kz * kz)
    inv_kr = 1. / kr
    sinkr = np.sin(kr)
    coskr = np.cos(kr)
    cosθ = kz * inv_kr
    sinθ = kρ * inv_kr
    if kρ > 0.:
        cosφ = kx / kρ
        sinφ = ky / kρ
    else:
        cosφ = 1.
        sinφ = 0.

    # Riccati-Bessel starting values, page 478.  The sign of the
    # imaginary part selects h_n^(1) (z > 0) or h_n^(2) (z < 0).
    if kz > 0.:
        s = 1.
    elif kz < 0.:
        s = -1.
    else:
        s = 0.
    if not bohren:
        s = -s
    factor = 1.j * s
    ξ_nm2 = coskr + factor * sinkr   # \xi_{-1}(kr)
    ξ_nm1 = sinkr - factor * coskr   # \xi_0(kr)

    # Angular function starting values (4.47), page 95
    π_nm1 = 0.                       # \pi_0(\cos\theta)
    π_n = 1.                         # \pi_1(\cos\theta)

    # scattered field in spherical coordinates (r, θ, φ)
    Er = 0.j
    Eθ = 0.j
    Eφ = 0.j
    for n in range(1, an.shape[0]):
        # Legendre upward recurrence, Wiscombe (1980)
        swisc = π_n * cosθ
        twisc = swisc - π_nm1
        τ_n = π_nm1 - n * twisc           # -\tau_n(\cos\theta)

        # Riccati-Bessel upward recurrence, page 478
        ξ_n = c2[n] * (ξ_nm1 * inv_kr) - ξ_nm2
        Dn = n * (ξ_n * inv_kr) - ξ_nm1   # Deirmendjian

        # vector spherical harmonics (4.50)
        Mθ = π_n * ξ_n       # Mo1n[1], divided by cosφ/kr
        Mφ = τ_n * ξ_n       # Mo1n[2], divided by sinφ/kr
        Nθ = τ_n * Dn        # Ne1n[1], divided by cosφ/kr
        Nφ = π_n * Dn        # Ne1n[2], divided by sinφ/kr
        # Ne1n[0] = (n*n + n) * Mθ, folded into an0

        # the scattered field in spherical coordinates (4.45)
        Er += an0[n] * Mθ
        Eθ += an[n] * Nθ - bn[n] * Mθ
        Eφ += an[n] * Nφ - bn[n] * Mφ

        # upward recurrences
        π_nm1 = π_n
        π_n = swisc + c3[n] * twisc
        ξ_nm2 = ξ_nm1
        ξ_nm1 = ξ_n

    # restore geometric factors divided out of VSH for accuracy
    # ... the amplitudes depend on the azimuth from the polarization
    cosα = cosφ * cosψ + sinφ * sinψ
    sinα = sinφ * cosψ - cosφ * sinψ
    Er *= cosα * sinθ * inv_kr * inv_kr
    Eθ *= cosα * inv_kr
    Eφ *= sinα * inv_kr
    return Er, Eθ, Eφ, cosθ, sinθ, cosφ, sinφ


@njit(fastmath=True, cache=True, error_model='numpy')
def _aberration_phase(dx: float, dy: float, zsq: float, c: Reals) -> float:
    '''Phase of the Seidel aberrations at one point [radians].

    This is the phase of ``Aberrated._aberration``, which is the reference,
    without the piston.

    Parameters
    ----------
    dx, dy : float
        Displacement of the point from the particle [pixels].
    zsq : float
        Square of the height of the particle [pixels^2].
    c : numpy.ndarray, shape (8,)
        What :func:`_seidel_constants` returns.
    '''
    rsq = dx * dx + dy * dy
    Rsq = rsq + zsq
    u = rsq / Rsq
    # position relative to the aberration center
    ex = c[5] + dx
    ey = c[6] + dy
    w = (dx * ex + dy * ey) / (np.sqrt(Rsq) * c[7])
    esq = (ex * ex + ey * ey) / (c[7] * c[7])
    return (c[0] * u + c[1] * u * u + c[2] * u * w + c[3] * w * w
            + c[4] * esq * w)


def _seidel_constants(coefficients: Reals, r_p: Reals, n_m: float) -> Reals:
    '''Constants of :func:`_aberration_phase` for one particle.

    Parameters
    ----------
    coefficients : numpy.ndarray, shape (8,)
        Defocus, spherical aberration, coma, astigmatism and distortion
        [wavelengths], the aberration center ``x_c`` and ``y_c`` [pixels],
        and the wavelength in vacuum [pixels].
    r_p : numpy.ndarray, shape (3,)
        Position of the particle [pixels].
    n_m : float
        Refractive index of the medium.

    Returns
    -------
    constants : numpy.ndarray, shape (8,)
        The five prefactors [radians], the displacement of the particle from
        the aberration center [pixels], and the wavelength [pixels].
    '''
    constants = np.array(coefficients, dtype=np.float64)
    constants[:5] *= np.pi * np.array([4. * n_m**2,
                                       8. * n_m**4,
                                       6. * n_m**3,
                                       4. * n_m**2,
                                       2. * n_m])
    constants[5:7] = r_p[:2] - constants[5:7]
    return constants


#: The constants of a model without aberrations.
_NO_ABERRATIONS = np.empty(0)


def _make_kernel(parallel: bool) -> Kernel:
    '''Compile the scattered-field kernel.

    Parameters
    ----------
    parallel : bool
        If True, the loop over points is a ``prange`` and runs on all
        Numba threads; otherwise it is an ordinary loop.

    Returns
    -------
    kernel : numba.core.registry.CPUDispatcher
        ``kernel(kdr, an0, an, bn, c2, c3, cosψ, sinψ, out, cartesian,
        bohren)``, which writes the field of every point of ``kdr`` into
        ``out``.
    '''
    loop = prange if parallel else range

    @njit(fastmath=True, cache=True, parallel=parallel, error_model='numpy')
    def kernel(kdr: Reals,
               an0: Complexes,
               an: Complexes,
               bn: Complexes,
               c2: Reals,
               c3: Reals,
               cosψ: float,
               sinψ: float,
               out: Complexes,
               cartesian: bool,
               bohren: bool) -> None:
        '''Scattered field, one point at a time.

        The partial-wave sums of all points are independent, so the
        loop over points can run in parallel.
        '''
        npts = kdr.shape[1]
        for i in loop(npts):
            Er, Eθ, Eφ, cosθ, sinθ, cosφ, sinφ = _point(
                kdr[0, i],
                kdr[1, i],
                kdr[2, i],
                an0,
                an,
                bn,
                c2,
                c3,
                cosψ,
                sinψ,
                bohren,
            )
            if cartesian:       # the axes of the camera
                out[0, i] = (Er * sinθ * cosφ + Eθ * cosθ * cosφ
                             - Eφ * sinφ)
                out[1, i] = (Er * sinθ * sinφ + Eθ * cosθ * sinφ
                             + Eφ * cosφ)
                out[2, i] = Er * cosθ - Eθ * sinθ
            else:
                out[0, i] = Er
                out[1, i] = Eθ
                out[2, i] = Eφ

    return kernel


def _make_intensity_kernel(parallel: bool) -> IntensityKernel:
    '''Compile the kernel for the hologram of one particle.

    Parameters
    ----------
    parallel : bool
        If True, the loop over points is a ``prange`` and runs on all
        Numba threads; otherwise it is an ordinary loop.

    Returns
    -------
    kernel : numba.core.registry.CPUDispatcher
        ``kernel(coordinates, r_p, k, phase, seidel, an0, an, bn, c2, c3,
        cosψ, sinψ, out, bohren)``, which writes the intensity at every
        point of ``coordinates`` into ``out``.  ``seidel`` has the constants of
        :func:`_aberration_phase`, or is empty without aberrations.
    '''
    loop = prange if parallel else range

    @njit(fastmath=True, cache=True, parallel=parallel, error_model='numpy')
    def kernel(coordinates: Reals,
               r_p: Reals,
               k: float,
               phase: complex,
               seidel: Reals,
               an0: Complexes,
               an: Complexes,
               bn: Complexes,
               c2: Reals,
               c3: Reals,
               cosψ: float,
               sinψ: float,
               out: Reals,
               bohren: bool) -> None:
        '''Intensity of the field and the reference wave, by points.

        No array of the field is made: writing one, and reading it again
        to form the intensity, takes a good part of the time of a
        hologram when the loop runs on many threads.
        '''
        aberrated = seidel.shape[0] > 0
        zsq = r_p[2] * r_p[2]
        for i in loop(coordinates.shape[1]):
            dx = coordinates[0, i] - r_p[0]
            dy = coordinates[1, i] - r_p[1]
            Er, Eθ, Eφ, cosθ, sinθ, cosφ, sinφ = _point(
                k * dx,
                k * dy,
                k * (coordinates[2, i] - r_p[2]),
                an0,
                an,
                bn,
                c2,
                c3,
                cosψ,
                sinψ,
                bohren,
            )
            # |ε + E|^2 = 1 + 2 Re(ε.E) + |E|^2 for the polarization ε, where
            # |E|^2 is the same in spherical coordinates and does not depend
            # on the phase
            cosα = cosφ * cosψ + sinφ * sinψ
            sinα = sinφ * cosψ - cosφ * sinψ
            Eε = phase * (Er * sinθ * cosα + Eθ * cosθ * cosα - Eφ * sinα)
            if aberrated:
                angle = _aberration_phase(dx, dy, zsq, seidel)
                Eε *= np.cos(angle) + 1.j * np.sin(angle)
            out[i] = (1. + 2. * Eε.real
                      + Er.real * Er.real + Er.imag * Er.imag
                      + Eθ.real * Eθ.real + Eθ.imag * Eθ.imag
                      + Eφ.real * Eφ.real + Eφ.imag * Eφ.imag)

    return kernel


_serial_kernel = _make_kernel(False)
_parallel_kernel = _make_kernel(True)
_serial_intensity = _make_intensity_kernel(False)
_parallel_intensity = _make_intensity_kernel(True)

# Numba's default threading layer ('workqueue') aborts the process if a
# parallel kernel is entered by two Python threads at once.  Serializing the
# launches makes concurrent use safe with every threading layer.
_PARALLEL_LOCK = threading.Lock()

# The OpenMP threading layers hang when a process created by fork() enters a
# parallel region of a parent that has already used one.  Python 3.13 and
# earlier use fork() for multiprocessing on Linux, including the workers of
# scipy.optimize.differential_evolution in DEEstimator.  A forked child
# therefore always evaluates on one thread, which is also what a pool of
# worker processes should do.
_FORKED = False


def _after_fork_in_child() -> None:
    '''Make a forked child process evaluate on one thread.'''
    global _FORKED, _PARALLEL_LOCK
    _FORKED = True
    _PARALLEL_LOCK = threading.Lock()     # may have been held at fork time


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork_in_child)


class numbaLorenzMie(LorenzMie):
    '''LorenzMie accelerated with Numba JIT compilation.

    Overrides :meth:`lorenzmie` with a Numba-compiled kernel that carries
    each point through the partial-wave recurrences with scalar
    variables, so that no temporary arrays are created.  (A kernel
    written with array expressions, as in the NumPy implementation,
    allocates and streams a temporary for every statement and is no
    faster than NumPy.)  The first call triggers JIT compilation
    (warm-up); subsequent calls use the cached compiled function.

    :meth:`hologram` has a kernel of its own for a single particle, which
    computes the intensity directly, aberrations included.  Several
    particles, and a subclass that changes the field in another way, take the
    intensity of ``field()``.

    The class attribute ``method = 'numba numpy'`` allows
    :class:`~pylorenzmie.analysis.Optimizer` to select a compatible model.

    Parameters
    ----------
    coordinates, particle, instrument
        Forwarded to :class:`~pylorenzmie.theory.LorenzMie.LorenzMie`.

    Attributes
    ----------
    parallel : bool
        Evaluate on all Numba threads. Default: ``True``.
    parallel_threshold : int
        Smallest number of points evaluated in parallel; smaller
        evaluations run on one thread, where the cost of starting the
        threads would outweigh the gain. Default: 2048.

    Notes
    -----
    **Parallel execution.**
    The points of a hologram are independent of each other, so the
    kernel is parallel by default: on a ten-core machine it is about 3
    to 5 times faster than one thread of the same kernel for 10^4 or more
    points, which is roughly 4 times faster than the NumPy calculator on
    one thread and 10 to 20 times faster with threads. Parallel
    execution is the right choice when this
    calculator is the only thing using the processor, as in fitting
    one hologram after another. Fall back to one thread, with
    ``model.parallel = False`` for one model or ``numbaLorenzMie.parallel
    = False`` for all, when:

    * your code already runs many calculations at once, for example in
      a pool of worker processes (``multiprocessing``, ``joblib``,
      ``concurrent.futures``) with a worker per core. Threads in every
      worker then compete for the same cores, which is slower than one
      thread per worker. Either set ``parallel = False`` in the workers
      or share the cores by limiting the threads of each worker with
      :func:`numba.set_num_threads` or, before Numba is imported,
      the ``NUMBA_NUM_THREADS`` environment variable;
    * the calculator is called from inside another Numba parallel
      function (a ``prange`` loop). Nested parallel regions are not
      supported by Numba's default threading layer and abort the
      process;
    * you need the processor for something else at the same time, such
      as a responsive user interface, or reproducible timings.

    In a process created by ``fork`` (the default start method of
    :mod:`multiprocessing` on Linux through Python 3.13, used by the
    workers of :class:`~pylorenzmie.analysis.DEEstimator`) the calculator
    always runs on one thread, whatever :attr:`parallel` says, because
    the OpenMP threading layers hang when a forked process enters a
    parallel region. Worker processes started with ``spawn`` or
    ``forkserver`` are new interpreters and do use the threads, so the
    first item above applies to them.

    Calls from several Python threads at the same time are safe: they
    are serialized, because Numba's default ``workqueue`` threading
    layer aborts the process when two threads enter a parallel region at
    once. The calls then take turns using all of the cores. For
    simultaneous calls, use ``parallel = False`` in each thread.

    The field is undefined at the center of the particle, where
    :math:`kr = 0`. As in the NumPy implementation, such a point (a pixel
    that coincides with a particle at :math:`z_p = 0`) gives NaN, which
    propagates to the hologram, and no exception is raised.

    The field returned by :meth:`lorenzmie` is a working array that is
    overwritten by the next call.

    See Also
    --------
    ~pylorenzmie.theory.LorenzMie.LorenzMie : the NumPy calculator that this
        class accelerates.
    ~pylorenzmie.theory.torchLorenzMie.torchLorenzMie : calculator for GPUs.
    ~pylorenzmie.theory.jaxLorenzMie.jaxLorenzMie : calculator with an
        analytical Jacobian.

    Examples
    --------
    >>> from pylorenzmie.theory import Sphere
    >>> from pylorenzmie.theory.numbaLorenzMie import numbaLorenzMie
    >>> model = numbaLorenzMie()
    >>> model.coordinates = model.meshgrid((201, 201))
    >>> model.particle = Sphere(a_p=0.75, n_p=1.45, x_p=100., y_p=100.,
    ...                         z_p=200.)
    >>> hologram = model.hologram().reshape(201, 201)
    >>> model.parallel = False         # one thread, for this model only
    '''

    method: str = 'numba numpy'
    parallel: bool = True

    def _allocate(self) -> None:
        super()._allocate()
        # only the two output buffers are used; free the others
        empty = np.empty((3, 0), dtype=complex)
        self.buffers[0] = empty
        self.buffers[1] = empty

    def lorenzmie(self,
                  ab: Coefficients,
                  kdr: Coordinates,
                  cartesian: bool = True,
                  bohren: bool = True) -> Field:
        '''Scattered field for given Mie coefficients and geometry.

        Parameters
        ----------
        ab : numpy.ndarray, shape (n_orders, 2)
            Mie scattering coefficients.
        kdr : numpy.ndarray, shape (3, npts)
            Wave-number-scaled displacement from particle to each
            coordinate point.
        cartesian : bool
            If True, return field projected onto Cartesian coordinates.
            Default: True.
        bohren : bool
            If True, use sign convention from Bohren and Huffman.
            Default: True.

        Returns
        -------
        field : numpy.ndarray, shape (3, npts), dtype complex
            Complex scattered field at each coordinate.  This is a
            working array of the calculator that the next call
            overwrites; copy it to keep it.  A point at the center of the
            particle (``kr = 0``) gives NaN.

        Notes
        -----
        The evaluation runs on all Numba threads when :attr:`parallel` is
        True, ``npts`` is at least :attr:`parallel_threshold` and the
        process was not created by ``fork``; otherwise on one thread.
        '''
        kdr = np.ascontiguousarray(kdr, dtype=np.float64)
        out = self.buffers[3] if cartesian else self.buffers[2]
        if out.shape[1] != kdr.shape[1]:
            out = np.empty((3, kdr.shape[1]), dtype=complex)
        args = (kdr, *_partial_wave_constants(ab), *self._polarized(),
                out, cartesian, bohren)
        if self._use_threads(kdr.shape[1]):
            with _PARALLEL_LOCK:
                _parallel_kernel(*args)
        else:
            _serial_kernel(*args)
        return out

    def _polarized(self) -> tuple[float, float]:
        '''Direction of the polarization in the image plane.'''
        angle = float(self.instrument.polarization)
        return math.cos(angle), math.sin(angle)

    def _use_threads(self, npts: int) -> bool:
        '''Whether to evaluate this many points on all Numba threads.'''
        return (self.parallel and not _FORKED
                and npts >= self.parallel_threshold)

    def _aberration_coefficients(self) -> Reals | None:
        '''Aberration coefficients for the kernel; None for no aberration.

        :func:`~pylorenzmie.theory.Aberrated` overrides this.
        '''
        return None

    def _kernel_has_the_field(self) -> bool:
        '''Whether the field is one that the intensity kernel computes.

        A subclass that overrides a step of the field must have its hologram
        computed from that field.  The exception is the class that
        :func:`~pylorenzmie.theory.Aberrated` makes, whose phase the kernel
        applies.  Every class down to this one is looked at, because an
        aberrated model can have such a subclass, or be made from one.
        '''
        steps = {'field', 'scattered_field', 'lorenzmie', '_aberration'}
        for cls in type(self).__mro__:
            if cls is numbaLorenzMie:
                break
            changed = steps & vars(cls).keys()
            if getattr(vars(cls).get('scattered_field'),
                       '_kernel_aberration',
                       False):
                changed -= {'scattered_field', '_aberration'}
            if changed:
                return False
        return True

    def hologram(self, bohren: bool = True) -> Image:
        if len(self.particle) != 1 or not self._kernel_has_the_field():
            return super().hologram(bohren=bohren)
        particle = self.particle[0]
        k = float(self.instrument.wavenumber())
        r_p = np.asarray(particle.r_p + particle.r_0, dtype=np.float64)
        ab = particle.ab(self.instrument.n_m, self.instrument.wavelength)
        coordinates = np.ascontiguousarray(self.coordinates, dtype=np.float64)
        npts = coordinates.shape[1]
        out = np.empty(npts)
        phase = complex(np.exp(1.j * (2. * np.pi * self.piston - k * r_p[2])))
        coefficients = self._aberration_coefficients()
        seidel = (_NO_ABERRATIONS if coefficients is None else
                  _seidel_constants(coefficients, r_p, self.instrument.n_m))
        args = (coordinates, r_p, k, phase, seidel,
                *_partial_wave_constants(ab), *self._polarized(), out, bohren)
        if self._use_threads(npts):
            with _PARALLEL_LOCK:
                _parallel_intensity(*args)
        else:
            _serial_intensity(*args)
        return out


if __name__ == '__main__':  # pragma: no cover
    numbaLorenzMie.example()
