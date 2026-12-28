'''Hologram of a spherocylinder from its T-matrix.

Provides :class:`TMatrixLorenzMie`, a calculator in the framework of
:class:`~pylorenzmie.theory.LorenzMie.LorenzMie` for
:class:`~pylorenzmie.theory.Spherocylinder.Spherocylinder`, the shape of a
rod-like bacterium.  The T-matrix of the particle comes from the extended
boundary condition method, and the
field from the sum over its vector spherical waves, which Numba compiles and
evaluates on all of the processor's cores.  An
:class:`~pylorenzmie.analysis.Optimizer.Optimizer` fits the position, the
orientation and the shape of the particle with it.

Requires the ``numba`` package (``pip install pylorenzmie[numba]``) and
raises :exc:`ImportError` if it is missing.  It is never chosen
automatically: import it from this module.

Notes
-----
The hologram is the interference of the incident plane wave with the field
that the particle scatters, as in the Lorenz-Mie analysis of spheres
(references 1 and 2).  Here the field of a sphere is replaced by the one that
the T-matrix of a spherocylinder gives (references 4 to 6; the
implementation is in ``pylorenzmie.theory._tmatrix``).

Wang, Garmann and Manoharan fitted holograms of swimming *E. coli* with the
scattered field of a spherocylinder from the discrete dipole approximation
(the code ADDA, through HoloPy), adjusting the refractive index, the radius,
the length, the position and the orientation with the Levenberg-Marquardt
algorithm (references 3, 7 and 8; reference 7 introduced the method for rods
and Janus particles).  This calculator takes the T-matrix of the body of
revolution in place of the discrete dipole approximation, and lets
:class:`~pylorenzmie.analysis.Optimizer.Optimizer` do the fit.

References
----------
1. S.-H. Lee, Y. Roichman, G.-R. Yi, S.-H. Kim, S.-M. Yang, A. van
   Blaaderen, P. van Oostrum and D. G. Grier, "Characterizing and tracking
   single colloidal particles with video holographic microscopy," *Optics
   Express* **15**, 18275-18282 (2007).
2. C. Martin, L. E. Altman, S. Rawat, A. Wang, D. G. Grier and V. N.
   Manoharan, "In-line holographic microscopy with model-based analysis,"
   *Nature Reviews Methods Primers* **2**, 83 (2022).
3. A. Wang, R. F. Garmann and V. N. Manoharan, "Tracking E. coli runs and
   tumbles with scattering solutions and digital holographic microscopy,"
   *Optics Express* **24**, 23719-23725 (2016).
4. P. C. Waterman, "Symmetry, unitarity, and geometry in electromagnetic
   scattering," *Physical Review D* **3**, 825-839 (1971).  The extended
   boundary condition method (T-matrix method).
5. M. I. Mishchenko, L. D. Travis and D. W. Mackowski, "T-matrix
   computations of light scattering by nonspherical particles: a review,"
   *Journal of Quantitative Spectroscopy and Radiative Transfer* **55**,
   535-575 (1996).  The method and its numerical aspects, including the
   instability for large or elongated particles.
6. M. I. Mishchenko and L. D. Travis, "Capabilities and limitations of a
   current FORTRAN implementation of the T-matrix method for randomly
   oriented, rotationally symmetric scatterers," *Journal of Quantitative
   Spectroscopy and Radiative Transfer* **60**, 309-324 (1998).  The
   limits of double precision for rotationally symmetric particles.
7. A. Wang, T. G. Dimiduk, J. Fung, S. Razavi, I. Kretzschmar, K. Chaudhary
   and V. N. Manoharan, "Using the discrete dipole approximation and
   holographic microscopy to measure rotational dynamics of non-spherical
   colloidal particles," *Journal of Quantitative Spectroscopy and Radiative
   Transfer* **146**, 499-509 (2014).
8. M. A. Yurkin and A. G. Hoekstra, "The discrete-dipole-approximation code
   ADDA: capabilities and known limitations," *Journal of Quantitative
   Spectroscopy and Radiative Transfer* **112**, 2234-2247 (2011).
'''

from collections import OrderedDict
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

import pylorenzmie.theory.numbaLorenzMie as _numba
from pylorenzmie.lib.lmtypes import Coordinates, Field
from pylorenzmie.theory._capsulefield import (
    Tables, coefficient_tables, frame, make_kernel, plane_wave_dense)
from pylorenzmie.theory._tmatrix import Blocks, capsule_profile, tmatrix
from pylorenzmie.theory.Instrument import Instrument
from pylorenzmie.theory.LorenzMie import LorenzMie
from pylorenzmie.theory.Particle import Particle
from pylorenzmie.theory.Sphere import ModelDomainError
from pylorenzmie.theory.Spherocylinder import Spherocylinder, director

_serial_kernel = make_kernel(False)
_parallel_kernel = make_kernel(True)
_TABLES: dict[int, Tables] = {}


def _tables(nmax: int) -> Tables:
    '''The recurrence coefficients of the Legendre functions, cached.'''
    if nmax not in _TABLES:
        _TABLES[nmax] = coefficient_tables(nmax)
    return _TABLES[nmax]


class _PixelGrid:
    '''The lines of the pixels of an image, and polynomials along them.

    Parameters
    ----------
    coordinates : numpy.ndarray
        Pixel coordinates, of an image or of some of its pixels.
    '''

    def __init__(self, coordinates: Coordinates) -> None:
        self.coordinates = coordinates
        self.x, column = np.unique(coordinates[0], return_inverse=True)
        self.y, row = np.unique(coordinates[1], return_inverse=True)
        #: Where each pixel is in the grid of all the lines.
        self.index = row * self.x.size + column
        self._nodes: dict[int, tuple] = {}

    @staticmethod
    def _along(line: NDArray[np.float64],
               order: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        '''Chebyshev nodes along a line and the matrix that interpolates from
        them to the pixels (the barycentric formula).'''
        angle = np.pi * (2. * np.arange(order) + 1.) / (2. * order)
        nodes = (line[0] + line[-1] + np.ptp(line) * np.cos(angle)) / 2.
        weights = np.sin(angle)
        weights[1::2] *= -1.
        distance = line[:, None] - nodes
        hit = distance == 0.
        distance[hit] = 1.
        matrix = weights / distance
        matrix /= matrix.sum(axis=1, keepdims=True)
        on_node = hit.any(axis=1)
        matrix[on_node] = hit[on_node]
        return nodes, matrix

    def nodes(self, order: int) -> tuple:
        '''The nodes in x and y [pixels] and the matrices to the pixels.'''
        if order not in self._nodes:
            x, to_x = self._along(self.x, order)
            y, to_y = self._along(self.y, order)
            self._nodes[order] = (x, y, to_x, to_y)
        return self._nodes[order]


class TMatrixLorenzMie(LorenzMie):
    '''Lorenz-Mie calculator for spherocylinders.

    Double-precision EBCM computes the T-matrix of a particle up to a size
    parameter ``k r_max`` (``r_max`` is half the length overall) of about 30,
    which is a length of 4 μm for a radius of 0.5 μm in water, and the model
    refuses a particle with more than :attr:`max_size`.  Larger particles
    need another method.

    The number of partial waves is chosen from the convergence of the
    field, once for a shape (:meth:`select_nmax`), and a fit that changes
    the shape keeps it until the radius changes by more than 10%, the
    length by more than 20% of its value (or 0.1 μm) or the index by more
    than 0.05.  :attr:`accuracy` is the estimate of the error of the field
    that goes with the order.  Set :attr:`fixed_nmax` to use one order
    always.

    The T-matrix has rounding noise of order 1e-7 as a function of the
    shape, so a finite difference over the default step of the optimizer is
    noise; :attr:`diff_steps` gives steps that resolve the derivative.

    Parameters
    ----------
    coordinates : numpy.ndarray
        Pixel coordinates, as for
        :class:`~pylorenzmie.theory.LorenzMie.LorenzMie`.
    particle : Spherocylinder or list of Spherocylinder
        Default: a :class:`~pylorenzmie.theory.Spherocylinder.Spherocylinder`.
    instrument : Instrument
        Default: the default instrument.

    Attributes
    ----------
    nmax : int or None
        Number of partial waves of the last calculation.
    accuracy : float or None
        Relative change of the field from ``nmax - 1`` to ``nmax``, an
        estimate of its error.
    max_error : float
        The model refuses a shape whose :attr:`accuracy` is worse than
        this (``ModelDomainError``).  Default: 0.01, below the noise of a
        hologram.
    fixed_nmax : int or None
        If not None, the number of partial waves, in place of the choice of
        :meth:`select_nmax`. Default: None.
    cache_size : int
        Number of T-matrices that the calculator keeps. Default: 8.
    interpolate : bool
        Compute the field at a few hundred points of the image and
        interpolate, where that is faster (see the Notes).  Set it to False
        to compute the field at every pixel. Default: True.

    Notes
    -----
    Without the factor ``exp(ikr) / r`` of an outgoing wave, the field varies
    over the image only as fast as the partial waves turn, which is slow for
    a particle that is not close to the focal plane.  This part is computed
    at the nodes of a Chebyshev grid and interpolated to the pixels, whose
    number then hardly matters.  There are enough nodes for a relative error
    below 1e-9.  Close to the focal plane, or for few
    pixels, the field is computed at every pixel.

    The field is Cartesian, with light propagating along ``+z``.  Setting
    ``cartesian`` or ``bohren`` to a value other than its default raises
    :exc:`NotImplementedError`.

    Examples
    --------
    >>> from pylorenzmie.theory import Instrument
    >>> from pylorenzmie.theory.Spherocylinder import Spherocylinder, director
    >>> from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie
    >>> coordinates = TMatrixLorenzMie.meshgrid((81, 81))
    >>> particle = Spherocylinder(x_p=40., y_p=40., z_p=200., theta=0.3)
    >>> model = TMatrixLorenzMie(coordinates=coordinates,
    ...                          particle=particle,
    ...                          instrument=Instrument(magnification=0.1))
    >>> hologram = model.hologram()
    '''

    method: str = 'numpy capsule'
    parallel: bool = True
    warpable: bool = False      # the field is not that of Mie coefficients

    #: See :class:`~pylorenzmie.theory.LorenzMie.LorenzMie`.  Steps that
    #: the rounding noise of the T-matrix does not dominate; the position
    #: and the angles do not rebuild the T-matrix and keep the default step.
    diff_steps: Mapping[str, float] = MappingProxyType({'a_p': 1e-4,
                                                        'l_p': 1e-3,
                                                        'n_p': 1e-5,
                                                        'k_p': 1e-5})

    #: Largest size parameter ``k r_max`` that the model computes.  Some
    #: shapes do not converge sooner (``k r_max`` of 22 to 35, depending
    #: on the shape and the index): see :attr:`max_error`.
    max_size: float = 36.

    #: Worst :attr:`accuracy` that the model accepts.  In double precision
    #: the EBCM breaks down at orders that a large particle needs, and the
    #: field then changes by a large fraction from one order to the next:
    #: a hologram that is wrong, not a hologram that is noisy.
    max_error: float = 1e-2

    interpolate: bool = True

    def __init__(self,
                 coordinates: Coordinates | None = None,
                 particle: Particle | list[Particle] | None = None,
                 instrument: Instrument | None = None) -> None:
        self._tcache: OrderedDict[tuple, tuple[Blocks, int]] = OrderedDict()
        self._shape0: tuple[float, float, complex] | None = None
        self._scatter: tuple[tuple, tuple] | None = None
        self.nmax: int | None = None
        self.accuracy: float | None = None
        self.fixed_nmax: int | None = None
        self.cache_size: int = 8
        self._grid: _PixelGrid | None = None
        super().__init__(coordinates=coordinates,
                         particle=particle or Spherocylinder(),
                         instrument=instrument)

    def select_nmax(self,
                    a: float,
                    length: float,
                    m: complex,
                    k: float,
                    maxstep: int = 16) -> tuple[int, float]:
        '''Number of partial waves from the convergence of the field.

        Scans the order upward from ``k r_max``, evaluates the field at 49
        sample points for a generic orientation, stops at the first
        blow-up and takes the order at which the field changes least.

        Parameters
        ----------
        a, length : float
            Radius and straight length of the particle, in μm.
        m : complex
            Refractive index of the particle relative to the medium.
        k : float
            Wave number in the medium, in rad/μm.
        maxstep : int
            Number of orders to try. Default: 16.

        Returns
        -------
        nmax : int
            The order.
        change : float
            The relative change of the field from ``nmax - 1``, an
            estimate of its error.
        '''
        kr = k * (a + length / 2.)
        R = frame(director(0.5, 0.4))
        g = np.arange(-60., 61., 20.)
        gx, gy = np.meshgrid(g, g)
        pts = np.ascontiguousarray(R.T @ np.stack(
            [gx.ravel() * 0.1, gy.ravel() * 0.1, np.full(gx.size, -15.)]))
        side = np.ones(gx.size)
        profile = capsule_profile(a, length, self._nodes(k, a, length))
        previous, best = None, (np.inf, int(kr) + 6)
        for nmax in range(int(kr) + 1, int(kr) + 1 + maxstep):
            blocks = tmatrix(nmax, k, k * m, profile)
            coefficients = self._coefficients(blocks, nmax, R)
            field = self._evaluate(pts, side, coefficients, k, nmax, False)
            if previous is not None:
                change = abs(field - previous).max() / abs(field).max()
                if not np.isfinite(change) or (change > 0.1
                                               and nmax > kr + 3):
                    break
                best = min(best, (change, nmax))
            previous = field
        return best[1], float(best[0])

    def fix_order(self) -> int:
        '''Choose the number of partial waves for the particle and keep it.

        Runs :meth:`select_nmax` for the shape of the current particle and
        sets :attr:`fixed_nmax` to the result, so that a fit that changes
        the shape does not choose again.

        Returns
        -------
        nmax : int
            The number of partial waves.

        Raises
        ------
        ModelDomainError
            If the shape is not one that the model computes.
        '''
        particle = self.single(Spherocylinder)
        n = complex(particle.n_p, particle.k_p)
        k = self.instrument.wavenumber(scaled=False)
        self._check(particle.a_p, particle.l_p, n, k)
        m = n / self.instrument.n_m
        a, length = particle.a_p, particle.l_p
        nmax, self.accuracy = self.select_nmax(a, length, m, k)
        self._converged(a, length, k)
        self.nmax = self.fixed_nmax = nmax
        return nmax

    @staticmethod
    def _nodes(k: float, a: float, length: float) -> int:
        '''Quadrature nodes of each panel of the surface.'''
        return max(60, int(2.4 * k * (a + length / 2.)))

    @staticmethod
    def _coefficients(blocks: Blocks,
                      nmax: int,
                      R: NDArray[np.float64],
                      polarization: float = 0.
                      ) -> tuple[NDArray[np.complex128],
                                 NDArray[np.complex128]]:
        '''Coefficients of the scattered wave of a plane wave along ``-z``.'''
        alpha, beta = plane_wave_dense(nmax,
                                       R.T @ np.array([0., 0., -1.]),
                                       R.T @ np.array([np.cos(polarization),
                                                       np.sin(polarization),
                                                       0.]))
        cM = np.zeros((2 * nmax + 1, nmax + 1), np.complex128)
        cN = np.zeros_like(cM)
        for m in range(-nmax, nmax + 1):
            low = max(1, abs(m))
            row = m + nmax
            c = blocks[m][1] @ np.concatenate([alpha[row, low:],
                                               beta[row, low:]])
            cM[row, low:] = c[:nmax + 1 - low]
            cN[row, low:] = c[nmax + 1 - low:]
        return cM, cN

    def _evaluate(self,
                  pts: NDArray[np.float64],
                  side: NDArray[np.float64],
                  coefficients: tuple[NDArray[np.complex128],
                                      NDArray[np.complex128]],
                  k: float,
                  nmax: int,
                  parallel: bool) -> Field:
        '''Cartesian field in the particle frame at points in μm, on the
        given sides of the particle (see ``make_kernel``).'''
        arguments = (np.ascontiguousarray(pts), side, *coefficients, k, nmax,
                     *_tables(nmax))
        if parallel and not _numba._FORKED:
            with _numba._PARALLEL_LOCK:
                return _parallel_kernel(*arguments)
        return _serial_kernel(*arguments)

    def _converged(self, a: float, length: float, k: float) -> None:
        '''Raise :exc:`ModelDomainError` if the last order did not converge.'''
        if self.accuracy is not None and not self.accuracy <= self.max_error:
            raise ModelDomainError(
                f'the field of a particle with k r_max = '
                f'{k * (a + length / 2.):.1f} does not converge in double '
                f'precision: it changes by {self.accuracy:.2g} between '
                f'orders, more than the {self.max_error:g} that the model '
                f'accepts; make the particle smaller')

    def _check(self, a: float, length: float, n: complex, k: float) -> None:
        '''Raise :exc:`ModelDomainError` for a shape the model refuses.'''
        if not (a > 0. and length >= 0.):
            raise ModelDomainError(f'a_p = {a:g} must be positive and '
                                   f'l_p = {length:g} must not be negative')
        if k * (a + length / 2.) > self.max_size:
            raise ModelDomainError(
                f'a particle with k r_max = {k * (a + length / 2.):.0f} is '
                f'larger than the {self.max_size:g} that the model computes')
        if not n.real > 0.:
            raise ModelDomainError(f'n_p = {n} is not physical')

    def _tmatrix(self,
                 a: float,
                 length: float,
                 n: complex,
                 k: float) -> tuple[Blocks, int]:
        '''T-matrix of a shape and its order, from the cache if possible.'''
        self._check(a, length, n, k)
        key = (a, length, n, k, self.fixed_nmax)
        if key in self._tcache:
            self._tcache.move_to_end(key)
            return self._tcache[key]
        m = n / self.instrument.n_m
        shape0 = self._shape0
        if self.fixed_nmax is not None:
            self.nmax = self.fixed_nmax
        elif (shape0 is None
              or abs(a - shape0[0]) > 0.1 * shape0[0]
              or abs(length - shape0[1]) > 0.2 * max(shape0[1], 0.5)
              or abs(n - shape0[2]) > 0.05):
            nmax, self.accuracy = self.select_nmax(a, length, m, k)
            self._converged(a, length, k)
            # only after the check: a refused order must not be reused for
            # a shape that is close to this one
            self.nmax = nmax
            self._shape0 = (a, length, n)
        assert self.nmax is not None
        profile = capsule_profile(a, length, self._nodes(k, a, length))
        self._tcache[key] = (tmatrix(self.nmax, k, k * m, profile), self.nmax)
        if len(self._tcache) > self.cache_size:
            self._tcache.popitem(last=False)
        return self._tcache[key]

    def scattered_field(self,
                        particle: Particle,
                        **kwargs: Any) -> Field:
        '''Electric field scattered by a spherocylinder.

        Parameters
        ----------
        particle : Spherocylinder
            The scattering particle.

        Returns
        -------
        field : numpy.ndarray, shape (3, npts), dtype complex
            Complex scattered field, including the propagation phase
            ``exp(-i k z_p)``.

        Raises
        ------
        TypeError
            If the particle is not a spherocylinder.
        NotImplementedError
            If ``cartesian`` or ``bohren`` is not True.
        ModelDomainError
            If the shape is not one that the model computes: a
            non-positive radius or index, or a particle larger than
            :attr:`max_size`.
        '''
        if not isinstance(particle, Spherocylinder):
            raise TypeError('TMatrixLorenzMie computes Spherocylinder, '
                            f'not {type(particle).__name__}')
        if not (kwargs.get('cartesian', True) and kwargs.get('bohren', True)):
            raise NotImplementedError('the field is Cartesian and '
                                      'propagates along +z')
        k = self.instrument.wavenumber(scaled=False)
        n = complex(particle.n_p, particle.k_p)
        blocks, nmax = self._tmatrix(particle.a_p, particle.l_p, n, k)
        R = frame(particle.u)
        r_p = particle.r_p + particle.r_0
        mag = self.instrument.magnification
        points = (self.coordinates - r_p[:, None]) * mag
        # the coefficients of the scattered wave depend on the shape and the
        # orientation only: the columns of a Jacobian in x, y and z reuse
        # them
        key = (particle.a_p, particle.l_p, n, k, particle.theta,
               particle.phi, nmax, self.instrument.polarization)
        if self._scatter is None or self._scatter[0] != key:
            self._scatter = (key, self._coefficients(
                blocks, nmax, R, self.instrument.polarization))
        coefficients = self._scatter[1]

        def field(points: NDArray[np.float64]) -> Field:
            parallel = (self.parallel
                        and points.shape[1] >= self.parallel_threshold)
            # the light propagates along -z
            side = np.where(points[2] > 0., -1., 1.)
            return R @ self._evaluate(R.T @ points,
                                      side,
                                      coefficients,
                                      k,
                                      nmax,
                                      parallel)

        size = particle.a_p + particle.l_p / 2.
        order = self._order(points, k, size) if self.interpolate else 0
        if order:
            values = self._interpolated(field, points, r_p, k, order)
        else:
            values = field(points)
        return values * np.exp(-1j * k * r_p[2] * mag)

    def _order(self,
               points: NDArray[np.float64],
               k: float,
               size: float) -> int:
        '''Nodes in each direction for the interpolation of the field, or 0
        if it is to be computed at every pixel.

        The polynomials must follow the partial waves up to ``k size``, seen
        from the distance of the image, and converge at the rate that the
        singularity at the particle allows.

        Parameters
        ----------
        points : numpy.ndarray
            Positions of the pixels relative to the particle, in μm.
        k : float
            Wave number in the medium, in rad/μm.
        size : float
            Half the length of the particle overall, in μm.
        '''
        npts = points.shape[1]
        if npts < 400 or np.ptp(points[2]) > 0.:
            return 0
        z = abs(float(points[2, 0]))
        if z == 0.:
            return 0
        needed = 0.
        for line in points[:2]:
            half = float(np.ptp(line)) / 2.
            if half == 0.:
                return 0
            # the particle, in units in which the line goes from -1 to 1:
            # the polynomials converge at the rate of the ellipse through it
            pole = complex(line.min() / half + 1., z / half)
            root = np.sqrt(pole**2 - 1.)
            rate = abs(np.log(abs(pole + root)))
            needed = max(needed, k * size * half / z + 27. / rate)
        if 3. * needed**2 > npts:
            return 0
        order = 4 * int(np.ceil(needed / 4.))
        if self._grid is None or self._grid.coordinates is not (
                self.coordinates):
            self._grid = _PixelGrid(self.coordinates)
        grid = self._grid
        # scattered points do not lie on the lines of a small grid
        return order if grid.x.size * grid.y.size <= 16 * npts else 0

    def _interpolated(self,
                      field: Callable[[NDArray[np.float64]], Field],
                      points: NDArray[np.float64],
                      r_p: NDArray[np.float64],
                      k: float,
                      order: int) -> Field:
        '''The field at the pixels from its values at a Chebyshev grid.'''
        grid = cast(_PixelGrid, self._grid)
        x, y, to_x, to_y = grid.nodes(order)
        mag = self.instrument.magnification
        gx, gy = np.meshgrid((x - r_p[0]) * mag, (y - r_p[1]) * mag)
        z = points[2, 0]
        nodes = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
        ik = -1j * k if z > 0. else 1j * k
        r = np.sqrt(np.sum(nodes**2, axis=0))
        smooth = (field(nodes) * (r * np.exp(-ik * r))).reshape(3, *gx.shape)
        r = np.sqrt(np.sum(points**2, axis=0))
        values = (to_y @ smooth @ to_x.T).reshape(3, -1)[:, grid.index]
        return values * (np.exp(ik * r) / r)
