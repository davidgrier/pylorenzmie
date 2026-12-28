'''Lorenz-Mie scattered field and hologram, in NumPy.

:class:`LorenzMie` is the reference calculator.  For each particle it forms
the scattered field of a plane wave that is linearly polarized and
propagates along -z, so that a particle above the focal plane has a positive
``z_p``, evaluates it at the pixel ``coordinates``, and interferes it with
the incident wave to give the hologram :math:`|\\hat{\\epsilon} + E_s|^2`,
with the background normalized to 1.  The polarization
:math:`\\hat{\\epsilon}` is along x unless ``Instrument.polarization`` says
otherwise.  The partial-wave sum uses the upward recurrences
of Wiscombe for the angular functions and of the Riccati-Bessel functions
with Deirmendjian's derivative.

Coordinates and particle positions are in pixels, lengths in micrometers.
The accelerated calculators are subclasses that replace
:meth:`~LorenzMie.lorenzmie`:

* :class:`~pylorenzmie.theory.numbaLorenzMie.numbaLorenzMie`, for the CPU,
  which is the default when Numba is installed;
* :class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie`, for GPUs;
* :class:`~pylorenzmie.theory.cupyLorenzMie.cupyLorenzMie`, for NVIDIA GPUs;
* :class:`~pylorenzmie.theory.jaxLorenzMie.jaxLorenzMie`, with an analytical
  Jacobian.

:func:`~pylorenzmie.theory.Aberrated.Aberrated` adds the aberrations of the
microscope to any of them.

The class attribute ``method`` names the calculator, and an
:class:`~pylorenzmie.analysis.Optimizer.Optimizer` uses it to check that it
can work with the model.
'''

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, TypeVar, overload

import numpy as np

from pylorenzmie.lib import LMObject
from pylorenzmie.lib.lmtypes import (Coordinates, Coefficients, Field,
                                   Image, Properties)
from pylorenzmie.theory import (Particle, Sphere, Instrument)

P = TypeVar('P', bound=Particle)


class LorenzMie(LMObject):
    '''Scattered light field computed with Generalized Lorenz-Mie theory.

    Computes the electric field scattered by one or more particles,
    then forms a synthetic hologram by interfering the scattered field
    with the incident plane wave.  The incident illumination is assumed
    to be a plane wave propagating along -z and linearly polarized in the
    direction of ``Instrument.polarization``, by default along x.

    The class attribute ``method`` is used by
    :class:`~pylorenzmie.analysis.Optimizer.Optimizer` to select a compatible
    calculator.

    Attributes
    ----------
    coordinates : numpy.ndarray
        Pixel coordinates at which the field is evaluated,
        shape ``(3, npts)``. Defaults to a 201×201 grid if not supplied.
    particle : Particle or list of Particle
        Scattering particle(s).  Defaults to a
        :class:`~pylorenzmie.theory.Sphere.Sphere`.
    instrument : Instrument
        Optical parameters of the microscope.

    References
    ----------
    1. C. F. Bohren and D. R. Huffman, *Absorption and Scattering
       of Light by Small Particles* (Wiley, 1983), Chapter 4.
    2. W. J. Wiscombe, "Improved Mie scattering algorithms,"
       *Appl. Opt.* **19**, 1505–1509 (1980).
    3. W. J. Lentz, "Generating Bessel functions in Mie scattering
       calculations using continued fractions,"
       *Appl. Opt.* **15**, 668–671 (1976).
    4. S.-H. Lee, Y. Roichman, G.-R. Yi, S.-H. Kim, S.-M. Yang,
       A. van Blaaderen, P. van Oostrum and D. G. Grier,
       "Characterizing and tracking single colloidal particles with
       video holographic microscopy,"
       *Opt. Express* **15**, 18275–18282 (2007).
    5. F. C. Cheong, B. Sun, R. Dreyfus, J. Amato-Grill, K. Xiao,
       L. Dixon and D. G. Grier,
       "Flow visualization and flow cytometry with holographic video
       microscopy," *Opt. Express* **17**, 13071–13079 (2009).
    '''

    method: str = 'numpy'

    #: Whether a calculator may use several threads.  Only the Numba one
    #: does; turn it off when the calling code is already parallel.
    parallel: bool = False

    #: Number of points below which a parallel calculator stays on one thread.
    parallel_threshold: int = 2048

    #: Whether a pool of worker processes can use the calculator.  One that
    #: holds the memory of a device can be neither forked nor pickled.
    fork_safe: bool = True

    #: The properties for which :meth:`jac` has the derivative of the
    #: hologram: none, for a calculator without an analytical Jacobian.
    jac_params: frozenset[str] = frozenset()

    #: Steps for the finite differences of the hologram, by property and in
    #: its units, for a calculator whose precision does not resolve the
    #: small steps that suit double precision.  A property of a particle of
    #: several (``z_p1``) takes the step of its name without the number.
    #: None, for double precision: the optimizer chooses the steps.
    diff_steps: Mapping[str, float] = MappingProxyType({})

    #: Whether the field is computed from the displacements of the points
    #: from the particle, so that :func:`~pylorenzmie.theory.Distorted`
    #: can evaluate it at warped points.  The GPU and JAX calculators form
    #: the field on a device, or inside a compiled graph, and do not.
    warpable: bool = True

    #: Constant phase of the scattered field, in cycles.  It is zero unless
    #: the model is aberrated.
    piston: float = 0.

    #: The phase mask of the aberrations for a particle at ``r_p``, which a
    #: model with aberrations provides (see
    #: :func:`~pylorenzmie.theory.Aberrated.Aberrated`); None without them.
    _aberration: Callable[[Coordinates], Any] | None = None

    def __init__(self,
                 coordinates: Coordinates | None = None,
                 particle: Particle | list[Particle] | None = None,
                 instrument: Instrument | None = None) -> None:
        super().__init__()
        self.coordinates = coordinates
        self.particle = particle or Sphere()
        self.instrument = instrument or Instrument()

    def __repr__(self) -> str:
        classname = self.__class__.__qualname__
        r = f'{classname}(instrument, particle)'
        inst = f'instrument={self.instrument!r}'.replace(',', ',\n\t')
        part = f'particle={self.particle!r}'.replace(',', ',\n\t')
        return '\n    '.join([r, inst, part])

    @overload
    def single(self) -> Particle: ...

    @overload
    def single(self, kind: type[P]) -> P: ...

    def single(self, kind: type[Particle] = Particle) -> Particle:
        '''Return the particle, which must be a single particle.

        A model can scatter from a list of particles, which has no position
        or properties of its own.  Code that reads or sets those asks for
        the particle with this method, so that a list is reported at once.

        Parameters
        ----------
        kind : type, optional
            The class that the particle must have.  Default: Particle.

        Returns
        -------
        Particle
            The particle, typed as *kind*.

        Raises
        ------
        TypeError
            If the model has a list of particles, or a particle that is not
            a *kind*.
        '''
        particle = self.particle
        if not isinstance(particle, kind):
            raise TypeError(
                f'the model needs a single {kind.__name__}, '
                f'not a {type(particle).__name__}')
        return particle

    @property
    def _aberrations_in_kernel(self) -> bool:
        '''True if the kernel of the calculator applies the aberrations.'''
        return False

    def _aberration_coefficients(self) -> np.ndarray | None:
        '''Coefficients of the aberrations, for a kernel that computes their
        phase; None without aberrations.

        :func:`~pylorenzmie.theory.Aberrated.Aberrated` overrides this.
        '''
        return None

    def _as_field(self, array: np.ndarray) -> Any:
        '''A complex array as the calculator computes with it: here, as it
        is.  A calculator on a GPU returns an array of the device.'''
        return array

    def jac(self) -> dict[str, np.ndarray]:
        '''Derivative of the hologram with respect to each property of
        ``jac_params``, by property.

        Raises
        ------
        NotImplementedError
            For a calculator that has no analytical Jacobian, which is
            one whose ``jac_params`` is empty.
        '''
        raise NotImplementedError(
            f'{type(self).__name__} has no analytical Jacobian')

    @property
    def properties(self) -> Properties:
        '''Adjustable parameters of the particle and the instrument.

        Setting them takes a dict of any of these names, and nothing is set
        if one of the names is not a parameter of the model.

        Raises
        ------
        ValueError
            On assignment, if a name is not a property of the model: a
            misspelled name, or an aberration of a model that has none.
        TypeError
            If the model has a list of particles, which have no properties
            of their own (see
            :meth:`~pylorenzmie.theory.LorenzMie.LorenzMie.single`).
        '''
        return {**self.single().properties,
                **self.instrument.properties}

    @properties.setter
    def properties(self, properties: Properties) -> None:
        # a name that the model does not have is a mistake, such as a typo:
        # it is reported before any value is set, and not ignored
        known = self.properties
        unknown = [name for name in properties if name not in known]
        if unknown:
            raise ValueError('not properties of the model: '
                             + ', '.join(map(repr, unknown)))
        for name, value in properties.items():
            if hasattr(self.particle, name):
                setattr(self.particle, name, value)
            elif hasattr(self.instrument, name):
                setattr(self.instrument, name, value)
            elif hasattr(self, name):
                setattr(self, name, value)

    @property
    def coordinates(self) -> Coordinates:
        '''Pixel coordinates at which the field is evaluated.

        Shape is always ``(3, npts)``.  If assigned a ``(2, npts)``
        array, the z-coordinates are set to zero.  Assigning ``None``
        creates a default 201×201 grid.
        '''
        return self._coordinates

    @coordinates.setter
    def coordinates(self, coordinates: Coordinates | None) -> None:
        self.logger.debug('Setting coordinates')
        if coordinates is None:
            c = self.meshgrid((201, 201))
        else:
            c = np.atleast_2d(coordinates)
        ndim, npts = c.shape
        if ndim > 3:
            raise ValueError(f'Incompatible shape: {c.shape=}')
        self._coordinates = np.vstack([c, np.zeros((3-ndim, npts))])
        self._allocate()

    def _allocate(self) -> None:
        '''Allocate working buffers.  Subclasses should override this.'''
        self.logger.debug('Allocating buffers')
        shape = self.coordinates.shape
        self.buffers = [np.empty(shape, dtype=complex) for _ in range(4)]

    def hologram(self, bohren: bool = True) -> Image:
        '''Hologram of the particle at the current coordinates.

        Parameters
        ----------
        bohren : bool
            If True (default), use +z along the propagation direction.
            If False, flip the orientation of z.

        Returns
        -------
        hologram : numpy.ndarray, shape (npts,)
            Computed hologram intensity at each coordinate.
        '''
        return self._intensity(bohren)

    def _intensity(self, bohren: bool) -> Any:
        '''The hologram, as an array of the device of the calculator.

        Every calculator comes this way.  One that has a kernel for the
        hologram of a single particle provides :meth:`_kernel_intensity`.
        '''
        if len(self.particle) == 1 and self._kernel_has_the_field():
            intensity = self._kernel_intensity(self.particle[0], bohren)
            if intensity is not None:
                return intensity
        return self._interfere(self._device_field(bohren))

    def _kernel_intensity(self, particle: Particle, bohren: bool) -> Any:
        '''Hologram of one particle from a kernel that forms no field.

        None if the calculator has no such kernel, or not for this
        particle: the hologram is then computed from :meth:`field`.
        '''
        return None

    def _kernel_has_the_field(self) -> bool:
        '''Whether the field is the one that a kernel for holograms computes.

        A subclass that overrides a step of the field must have its hologram
        computed from that field.  The exception is the class that
        :func:`~pylorenzmie.theory.Aberrated` makes, whose phase the kernels
        apply.  Every class down to the one with the kernel is looked at,
        because an aberrated model can have such a subclass, or be made from
        one.
        '''
        steps = {'field', 'scattered_field', 'lorenzmie', '_displacements',
                 '_aberration'}
        for cls in type(self).__mro__:
            if '_kernel_intensity' in vars(cls):
                break
            for step in steps & vars(cls).keys():
                if not getattr(vars(cls)[step], '_kernel_aberration', False):
                    return False
        return True

    def _device_field(self, bohren: bool) -> Any:
        '''The field, as an array of the device of the calculator.'''
        return self.field(bohren=bohren)

    def _interfere(self, field: Any) -> Any:
        '''Intensity of a field, which this changes, and the incident wave.'''
        polarization = self.instrument.polarization
        field[0, :] += np.cos(polarization)
        if polarization:
            field[1, :] += np.sin(polarization)
        return np.sum(field.real**2 + field.imag**2, axis=0)

    def scattered_field(self,
                        particle: 'Particle',
                        **kwargs: Any) -> Field:
        '''Electric field scattered by a single particle.

        Parameters
        ----------
        particle : Particle
            The scattering particle.
        **kwargs
            Passed to :meth:`lorenzmie` (``cartesian``, ``bohren``).

        Returns
        -------
        field : numpy.ndarray, shape (3, npts), dtype complex
            Complex scattered field, including the propagation phase
            ``exp(-i k z_p)``.
        '''
        k = self.instrument.wavenumber()
        r_p = particle.r_p + particle.r_0
        kdr = k * self._displacements(particle)
        ab = particle.ab(self.instrument.n_m, self.instrument.wavelength)
        return (self.lorenzmie(ab, kdr, **kwargs) *
                np.exp(-1.j * k * r_p[2]))

    def _displacements(self, particle: Particle) -> Coordinates:
        '''Displacement of every point from the particle, in pixels.'''
        r_p = particle.r_p + particle.r_0
        return self.coordinates - r_p[:, None]

    def _require_x_polarization(self) -> None:
        '''Raise an error for a calculator that knows no other direction.'''
        if self.instrument.polarization:
            raise NotImplementedError(
                f'{type(self).__name__} computes light that is polarized '
                f'along x: use another calculator, or set the polarization '
                f'of the instrument to 0')

    def _check_components(self, cartesian: bool) -> None:
        '''Raise a ValueError for spherical components of several fields.'''
        if not cartesian and len(self.particle) > 1:
            raise ValueError('the spherical components of the fields of '
                             'several particles cannot be added: each has '
                             'its own origin')

    def _zeros(self) -> Any:
        '''A field of zeros, as an array of the device of the calculator.'''
        return np.zeros(self.coordinates.shape, dtype=complex)

    def field(self, **kwargs: Any) -> Field:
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
        field : numpy.ndarray, shape (3, npts), dtype complex
            Complex electric field scattered by the particle, in an array
            that later calls do not change.

        Raises
        ------
        ValueError
            If ``cartesian`` is False for more than one particle.  The
            spherical components of each field refer to its own particle,
            so they cannot be added.
        '''
        self._check_components(kwargs.get('cartesian', True))
        field = self._zeros()
        for particle in self.particle:
            field += self.scattered_field(particle, **kwargs)
        return field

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
            Complex scattered field at each coordinate.
        '''
        norders = ab.shape[0]  # number of partial waves in sum
        Mo1n, Ne1n, Es, Ec = self.buffers

        # GEOMETRY
        # 1. particle displacement [pixel]
        # Note: The sign convention used here is appropriate
        # for illumination propagating in the -z direction.
        # This means that a particle forming an image in the
        # focal plane (z = 0) is located at positive z.
        # Accounting for this by flipping the axial coordinate
        # is equivalent to using a mirrored (left-handed)
        # coordinate system.
        kx = kdr[0, :]
        ky = kdr[1, :]
        kz = -kdr[2, :]
        shape = kx.shape

        # 2. geometric factors
        kρ = np.hypot(kx, ky)
        kr = np.hypot(kρ, kz)
        sinkr = np.sin(kr)
        coskr = np.cos(kr)

        # On the axis (kρ = 0) the azimuth is undefined, and any value is
        # correct because the field has no azimuthal dependence there:
        # use φ = 0, as arctan2 does.
        cosθ = kz / kr
        sinθ = kρ / kr
        off_axis = kρ > 0.
        cosφ = np.divide(kx, kρ, out=np.ones(shape), where=off_axis)
        sinφ = np.divide(ky, kρ, out=np.zeros(shape), where=off_axis)

        # SPECIAL FUNCTIONS
        # starting points for recursive function evaluation ...
        # 1. Riccati-Bessel radial functions, page 478.
        # Particles above the focal plane create diverging waves
        # described by Eq. (4.13) for $h_n^{(1)}(kr)$. These have z > 0.
        # Those below the focal plane appear to be converging from the
        # perspective of the camera. They are described by Eq. (4.14)
        # for $h_n^{(2)}(kr)$, and have z < 0. We can select the
        # appropriate case by applying the correct sign of the imaginary
        # part of the starting functions...
        factor = 1.j * np.sign(kz) if bohren else -1.j * np.sign(kz)
        ξ_nm2 = coskr + factor * sinkr  # \xi_{-1}(kr)
        ξ_nm1 = sinkr - factor * coskr  # \xi_0(kr)

        # 2. Angular functions (4.47), page 95
        # \pi_0(\cos\theta)
        π_nm1 = np.zeros(shape)
        # \pi_1(\cos\theta)
        π_n = np.ones(shape)

        # 3. Vector spherical harmonics: (r, θ, φ)
        Mo1n[0].fill(0.j)            # no radial component

        # Allocate memory for Wiscombe functions
        swisc = np.empty(shape)
        twisc = np.empty(shape)

        # storage for scattered field
        Es.fill(0.j)

        factor = 1.

        # COMPUTE field by summing partial waves
        for n in range(1, norders):
            # upward recurrences ...
            # 4. Legendre factor (4.47)
            # Method described by Wiscombe (1980)

            # swisc = π_n * cosθ
            # twisc = swisc - π_nm1
            np.multiply(π_n, cosθ, out=swisc)
            np.subtract(swisc, π_nm1, out=twisc)
            τ_n = π_nm1 - n * twisc  # -\tau_n(\cos\theta)

            # ... Riccati-Bessel function, page 478
            ξ_n = (2.*n - 1.) * (ξ_nm1 / kr) - ξ_nm2  # \xi_n(kr)

            # ... Deirmendjian's derivative
            Dn = n * (ξ_n / kr) - ξ_nm1

            # vector spherical harmonics (4.50)
            Mo1n[1] = π_n * ξ_n      # ... divided by cosφ/kr
            Mo1n[2] = τ_n * ξ_n      # ... divided by sinφ/kr
            Ne1n[0] = (n*n + n) * Mo1n[1]   # do not recompute π_n*ξ_n
            Ne1n[1] = τ_n * Dn       # ... divided by cosφ/kr
            Ne1n[2] = π_n * Dn       # ... divided by sinφ/kr

            # prefactor, page 93
            factor *= 1.j
            En = factor * (2.*n + 1.) / (n*n + n)

            # the scattered field in spherical coordinates (4.45)
            # Mo1n[0] == 0 always, so Es[0] has no Mo1n contribution
            an = 1.j * En * ab[n, 0]
            bn = En * ab[n, 1]
            Es[0] += an * Ne1n[0]
            Es[1] += an * Ne1n[1] - bn * Mo1n[1]
            Es[2] += an * Ne1n[2] - bn * Mo1n[2]

            # upward recurrences ...
            # ... angular functions (4.47)
            # Method described by Wiscombe (1980)
            π_nm1 = π_n
            π_n = swisc + (1. + 1./n) * twisc

            # ... Riccati-Bessel function
            ξ_nm2 = ξ_nm1
            ξ_nm1 = ξ_n
            # n: multipole sum

        # geometric factors were divided out of the vector
        # spherical harmonics for accuracy and efficiency ...
        # ... put them back at the end.
        # The amplitudes depend on the azimuth from the polarization.
        cosψ = np.cos(self.instrument.polarization)
        sinψ = np.sin(self.instrument.polarization)
        cosα = cosφ * cosψ + sinφ * sinψ
        sinα = sinφ * cosψ - cosφ * sinψ
        Es[0] *= cosα * sinθ / kr
        Es[1] *= cosα
        Es[2] *= sinα
        Es /= kr

        # By default, the scattered wave is returned in spherical
        # coordinates.  Project components onto Cartesian coordinates.
        # The incident wave propagates along z.  The axes are those of the
        # camera, whatever the polarization.
        if cartesian:
            Ec[0] = Es[0] * sinθ * cosφ
            Ec[0] += Es[1] * cosθ * cosφ
            Ec[0] -= Es[2] * sinφ

            Ec[1] = Es[0] * sinθ * sinφ
            Ec[1] += Es[1] * cosθ * sinφ
            Ec[1] += Es[2] * cosφ
            Ec[2] = Es[0] * cosθ - Es[1] * sinθ
            return Ec
        else:
            return Es

    @classmethod
    def example(cls,
                shape: tuple[int, int] = (201, 201),
                show: bool = True,
                **kwargs: Any) -> None:  # pragma: no cover
        import matplotlib.pyplot as plt
        from pylorenzmie.theory import (Sphere, Instrument)
        from time import perf_counter

        c = cls.meshgrid(shape)
        # Place two spheres in the field of view, above the focal plane
        pa = Sphere()
        pa.r_p = [150, 150, 200]
        pa.a_p = 0.5
        pa.n_p = 1.45
        pb = Sphere()
        pb.r_p = [100, 10, 250]
        pb.a_p = 1.
        pb.n_p = 1.45
        particle = [pa, pb]
        # Form image with default instrument
        instrument = Instrument()
        instrument.magnification = 0.048
        instrument.wavelength = 0.447
        instrument.n_m = 1.340
        # Use generalized Lorenz-Mie theory to compute field
        model = cls(coordinates=c, instrument=instrument, **kwargs)
        start = perf_counter()
        model.particle = particle
        hologram = model.hologram()
        print(f'Time to calculate: {perf_counter()-start:.1e} s')
        start = perf_counter()
        hologram = model.hologram()
        print(f'Second pass: {perf_counter()-start:.1e} s')
        # Optionally show hologram
        if show:
            plt.figure(num=f'{cls.__name__} example')
            plt.imshow(hologram.reshape(shape), cmap='gray')
            plt.show()


if __name__ == '__main__':  # pragma: no cover
    LorenzMie.example()
