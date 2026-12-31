'''Fits a sphere to its hologram with all the pixels, in a few steps.

A :class:`RadialOptimizer` makes the same fit as an
:class:`~pylorenzmie.analysis.Optimizer.Optimizer`, for one sphere, and is
made to be fast and to find the best of several solutions:

- The hologram of a sphere follows from the field along two lines, one along
  the polarization of the light and one across it, so the Lorenz-Mie
  calculation is made there and looked up at the pixels.
- The pixels are averaged in small sectors of narrow rings, so that every
  pixel counts and there are few values to fit.
- The fit begins with the radial profile, which depends on the height, the
  radius and the refractive index alone.  It is quick, so many starts can be
  tried.
- Two spheres whose light is delayed by a different number of whole
  wavelengths can have nearly the same hologram (Ruffner *et al.*).  When the
  best solution leaves some of the profile unexplained, the fit also tries
  its neighbors.  This often finds the right one, and not always, so good
  starts matter:
  :attr:`~RadialOptimizer.solutions` and ``unexplained`` tell what is left.

The noise of the image is not needed: it is measured by what the fit leaves.

A microscope that is not ideal is described by the model, if spherical
aberration is all that is wrong with it, or by a subclass that overrides
:meth:`RadialOptimizer.record`.

References
----------
D. B. Ruffner, F. C. Cheong, J. M. Blusewicz and L. A. Philips, "Lifting
degeneracy in holographic characterization of colloidal particles using
multi-color imaging," *Optics Express* **26**, 13239-13251 (2018).
`doi:10.1364/OE.26.013239 <https://doi.org/10.1364/OE.26.013239>`__
'''

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd

from pylorenzmie.analysis._fieldlines import (
    field_at, sector_sums, spherical_wave)
from pylorenzmie.lib.lmtypes import Field, Image
from pylorenzmie.theory import LorenzMie, Sphere

Array = NDArray[np.floating]
#: Residuals of the parameters and, if the second argument is True, also the
#: derivatives of the model, one row for each parameter.
Residuals = Callable[[Array, bool], tuple[Array, Array | None]]

#: Names of the values that are fitted.
VARIABLES = ('x_p', 'y_p', 'z_p', 'a_p', 'n_p')
#: Steps of the finite differences.
_STEPS = np.array([.02, .02, .2, 2e-4, 2e-4])
#: Step in a_p and n_p that is wider than the resonances of a large sphere,
#: which are so narrow that a derivative within one misleads a search.
_WIDE = .02
#: Largest change of each parameter in one step of a fit.
_LARGEST = np.array([15., 15., 15., .1, .1])
#: Spacing of the points of the lines [pixels].
_SPACING = .5
#: Width of the rings of the sectors [pixels], and sectors in each.
_WIDTH, _SECTORS = .5, 24
#: Fewest pixels that are worth a fit.
_FEWEST = 2000
#: Radii of the neighbors of a solution, relative to its own.
_SCALES = (.8, .87, .94, 1., 1.06, 1.14, 1.22)
#: Share of the profile that a solution may leave before its neighbors are
#: tried.
_UNEXPLAINED = .02
#: Zones of the radius, and directions, for the uncertainties.
_ZONES, _DIRECTIONS = (.238, .476), 8


class Solution(NamedTuple):
    '''A minimum of the misfit.

    Attributes
    ----------
    values : numpy.ndarray
        ``z_p`` [pixels], ``a_p`` [μm] and ``n_p``, after ``x_p`` and ``y_p``
        [pixels] if the pixels were fitted and not the profile.
    cost : float
        The number of values that were fitted times the logarithm of the mean
        square of what the solution leaves.  A difference of 1 between two
        solutions is one standard error.
    '''

    values: Array
    cost: float


class _Profile(NamedTuple):
    '''Average of the pixels in rings, and what the model needs for it.'''
    radius: Array
    value: Array
    along: Array            # mean squared cosine from the polarization
    weight: Array           # the squares add up to 1 for all the rings
    coordinates: Array


def distinct(solutions: Sequence[Solution],
             da: float = .012,
             dn: float = .025) -> list[Solution]:
    '''The best of the solutions that are the same.

    Parameters
    ----------
    solutions : sequence of Solution
        In any order.
    da, dn : float
        Solutions are the same if their radii differ by less than ``da`` [μm]
        and their refractive indexes by less than ``dn``.  Defaults: 0.012,
        0.025.

    Returns
    -------
    distinct : list of Solution
        Best first.  A solution whose cost is not finite is left out.
    '''
    best: list[Solution] = []
    for s in sorted(solutions, key=lambda s: s.cost):
        a, n = s.values[-2:]
        if np.isfinite(s.cost) and all(abs(a - b.values[-2]) > da
                                       or abs(n - b.values[-1]) > dn
                                       for b in best):
            best.append(s)
    return best


class RadialOptimizer:
    '''Fits one sphere to its hologram with all the pixels.

    Parameters
    ----------
    model : LorenzMie, optional
        The microscope and a :class:`~pylorenzmie.theory.Sphere.Sphere`.  It
        may have spherical aberration, defocus and a piston, but no
        aberration that is different in different directions.  It has the
        solution after a fit.  Default: a new
        :class:`~pylorenzmie.theory.LorenzMie.LorenzMie`.
    radius : float, optional
        Radius of the part of the image that is used [vacuum wavelengths].
        Default: 112.8.
    largest : float, optional
        Largest radius of a sphere [μm].  Default: 8.

    Attributes
    ----------
    solutions : list of Solution
        The distinct solutions of the last fit, best first.

    Examples
    --------
    >>> optimizer = RadialOptimizer(model)
    >>> result = optimizer.optimize(image, 512., 480., [(700., 0.8, 1.45)])
    '''

    def __init__(self,
                 model: LorenzMie | None = None,
                 radius: float = 112.8,
                 largest: float = 8.) -> None:
        self.model = LorenzMie() if model is None else model
        self.radius = radius
        self.largest = largest
        self.solutions: list[Solution] = []
        self._lines = self._line_model()

    def record(self, field: Field, dx: Array, dy: Array, z_p: float) -> Image:
        '''The normalized image that the camera records.

        Override this method for a microscope that is not ideal.

        Parameters
        ----------
        field : numpy.ndarray, shape (3, n)
            What the sphere scatters, relative to the illumination: the
            components along the polarization, across it and along the axis.
        dx, dy : numpy.ndarray, shape (n,)
            Displacements from the particle in the axes of the camera
            [pixels].
        z_p : float
            Height of the particle [pixels].

        Returns
        -------
        image : numpy.ndarray, shape (n,)
            The background is 1.
        '''
        return 1. + 2. * field[0].real + (field.real ** 2
                                          + field.imag ** 2).sum(axis=0)

    @property
    def spherical(self) -> float:
        '''Spherical aberration of the model [wavelengths in vacuum].

        It can be changed after :meth:`load`, to compare several values for
        the same hologram.  Setting it raises a `TypeError` if the model is
        not one that :func:`~pylorenzmie.theory.Distorted` makes.
        '''
        return float(getattr(self.model, 'spherical', 0.))

    @spherical.setter
    def spherical(self, spherical: float) -> None:
        models: tuple[Any, ...] = self.model, self._lines
        for model in models:
            if not hasattr(model, 'spherical'):
                raise TypeError('the model has no spherical aberration')
            model.spherical = float(spherical)

    # The data

    def load(self, image: Image, x_p: float, y_p: float) -> RadialOptimizer:
        '''Prepares the hologram of one particle.

        Parameters
        ----------
        image : numpy.ndarray, shape (ny, nx)
            Normalized image, with a background of 1.  Pixels that are not
            finite are left out, which is how to exclude those that are
            saturated or belong to a neighbor.
        x_p, y_p : float
            Center of the hologram [pixels], to within a pixel or so.

        Returns
        -------
        optimizer : RadialOptimizer
            Itself.

        Raises
        ------
        ValueError
            If the image has too few pixels around the center.
        '''
        self._lines = self._line_model()
        self.solutions = []
        instrument = self.model.instrument
        reach = self.radius * instrument.wavelength / instrument.magnification
        y0, x0 = max(int(y_p - reach), 0), max(int(x_p - reach), 0)
        crop = np.asarray(image)[y0:max(int(y_p + reach) + 1, 0),
                                 x0:max(int(x_p + reach) + 1, 0)]
        y, x = np.ogrid[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]
        inside = (x - x_p) ** 2 + (y - y_p) ** 2 < reach ** 2
        row, column = np.nonzero(np.isfinite(crop) & inside)
        if len(row) < _FEWEST:
            raise ValueError(f'only {len(row)} pixels around '
                             f'({x_p:g}, {y_p:g}) can be used')
        self._reach = reach
        self._pixels = (column + float(x0), row + float(y0),
                        crop[row, column].astype(float))
        k = np.arange(-1, int((reach + 30.) / _SPACING) + 5) * _SPACING
        self._r = k
        self._grid = self._cross(k)
        self._measure_profile(x_p, y_p)
        self._average(x_p, y_p)
        return self

    def _line_model(self) -> LorenzMie:
        '''A copy of the model, with the sphere at the origin and light that
        is polarized along x'''
        self.model.single(Sphere)
        for name in ('coma', 'astigmatism', 'fieldcurvature', 'distortion'):
            if self.model.properties.get(name):
                raise ValueError(f'a hologram with {name} is not radial')
        model = deepcopy(self.model)
        model.parallel = False
        model.instrument.polarization = 0.
        sphere = model.single(Sphere)
        sphere.x_p = sphere.y_p = 0.
        return model

    @property
    def _axes(self) -> tuple[float, float]:
        '''Cosine and sine of the direction of the polarization'''
        angle = self.model.instrument.polarization
        return float(np.cos(angle)), float(np.sin(angle))

    @staticmethod
    def _cross(r: Array) -> Array:
        '''Points at the distances r along x, and then along y'''
        zero = np.zeros_like(r)
        return np.vstack([np.r_[r, zero], np.r_[zero, r], np.r_[zero, zero]])

    def _measure_profile(self, x_p: float, y_p: float) -> None:
        '''Averages the pixels in rings around a center'''
        x, y, b = self._pixels
        c, s = self._axes
        dx, dy = x - x_p, y - y_p
        along, across = dx * c + dy * s, dy * c - dx * s
        sums = sector_sums(along, across, b, 1., int(self._reach))
        good = np.flatnonzero(sums[0] > 3)
        n = sums[0, good]
        means = sums[[3, 4, 6]][:, good] / n
        weight = np.sqrt(n / n.sum())
        self._profiles = []
        for k in (slice(None), slice(1, None, 3)):
            radius, value, along = (mean[k] for mean in means)
            share = np.sqrt(n[k] / n[k].sum())
            self._profiles.append(
                _Profile(radius, value, along, share, self._cross(radius)))
        # power of the rings, and of what is not in the rings: the noise
        power = np.sum((weight * (means[1] - 1.)) ** 2)
        noise = max(np.mean((b - 1.) ** 2)
                    - power * n.sum() / len(b), 1e-12)
        self._profile_noise = noise / len(b)
        #: signal-to-noise ratio of the rings, whatever makes them
        self.signal = float(np.sqrt(max(power * n.sum() / noise - len(n),
                                        0.)))

    def _average(self, x_p: float, y_p: float) -> None:
        '''Averages the pixels in sectors of narrow rings'''
        x, y, b = self._pixels
        dx, dy, rings = x - x_p, y - y_p, int(self._reach / _WIDTH)
        sums = sector_sums(dx, dy, b, _WIDTH, rings, _SECTORS)
        n, sx, sy, sr, sb, sb2, _ = sums[:, sums[0] > 0]
        # The mean position of the pixels of an arc is nearer to the center
        # than they are: only its direction is used, with their mean radius.
        scale = sr / n / np.maximum(np.hypot(sx, sy), 1e-9)
        self._x, self._y = x_p + sx * scale, y_p + sy * scale
        self._b = sb / n
        self._weight = np.sqrt(n)
        self._count = n.sum()
        self._within = float(np.sum(sb2 - sb ** 2 / n))

    # The model

    def _field(self, points: Array, z_p: float, a_p: float, n_p: float
               ) -> Field:
        model = self._lines
        sphere = model.single(Sphere)
        sphere.z_p, sphere.a_p, sphere.n_p = float(z_p), float(a_p), float(n_p)
        model.coordinates = points
        return np.asarray(model.field())

    @property
    def _k(self) -> float:
        return self.model.instrument.wavenumber()

    def _on_lines(self, values: Array) -> Field:
        '''The field of (z_p, a_p, n_p) on the lines, for field_at'''
        field = self._field(self._grid, *values)
        m = len(self._r)
        wave = spherical_wave(self._k, self._r, float(values[0])).conj()
        return np.array([field[0, :m], field[0, m:], field[2, :m]]) * wave

    def _look_up(self, lines: Field, x_p: float, y_p: float, z_p: float
                 ) -> Image:
        c, s = self._axes
        dx, dy = self._x - x_p, self._y - y_p
        along, across = dx * c + dy * s, dy * c - dx * s
        field = field_at(lines, _SPACING, self._k, along, across, float(z_p))
        return self.record(field, dx, dy, z_p)

    def hologram(self, values: Array) -> Image:
        '''The hologram of a sphere, where the pixels were averaged.

        Parameters
        ----------
        values : array_like
            ``x_p``, ``y_p``, ``z_p``, ``a_p`` and ``n_p``.

        Returns
        -------
        image : numpy.ndarray
            One value for each sector, as in :attr:`data`.
        '''
        return self._look_up(self._on_lines(values[2:]), *values[:3])

    def field(self, values: ArrayLike, reach: float
              ) -> Callable[[Array, Array], Field]:
        '''The field of a sphere, for points anywhere around it.

        No hologram has to be loaded.  The fields of several spheres add,
        and :meth:`record` makes the image of the sum.

        Parameters
        ----------
        values : array_like
            ``z_p`` [pixels], ``a_p`` [μm] and ``n_p``.
        reach : float
            Largest distance from the center [pixels].

        Returns
        -------
        field : callable
            ``field(dx, dy)`` is the field, of shape (3, n), at n
            displacements from the center in the axes of the camera [pixels],
            as :meth:`record` takes it.
        '''
        source = copy(self)
        source._lines = self._line_model()
        source._r = np.arange(-1, int((reach + 30.) / _SPACING) + 5
                              ) * _SPACING
        source._grid = self._cross(source._r)
        values = np.asarray(values, float)
        lines = source._on_lines(values)
        k, z_p = self._k, float(values[0])
        c, s = self._axes

        def field(dx: Array, dy: Array) -> Field:
            along, across = dx * c + dy * s, dy * c - dx * s
            return field_at(lines, _SPACING, k, along, across, z_p)
        return field

    @property
    def data(self) -> tuple[Array, Array, Array, Array]:
        '''Positions of the sectors [pixels], averages and numbers of their
        pixels, which is what is fitted.'''
        return self._x, self._y, self._b, self._weight ** 2

    # The fits

    def linearize(self, values: ArrayLike) -> tuple[Array, Array]:
        '''What a solution leaves, and how the hologram changes with it.

        Parameters
        ----------
        values : array_like
            ``x_p``, ``y_p``, ``z_p``, ``a_p`` and ``n_p``.

        Returns
        -------
        residuals : numpy.ndarray, shape (n,)
            The averages less the hologram, as in :attr:`data`.
        derivatives : numpy.ndarray, shape (5, n)
            Of the hologram, by each of the values.
        '''
        values = np.asarray(values, float)
        lines = self._on_lines(values[2:])
        image = self._look_up(lines, *values[:3])
        jac = np.empty((5, len(image)))
        for i, step in enumerate(_STEPS):
            t = np.array(values, float)
            t[i] += step
            moved = (self._look_up(lines, *t[:3]) if i < 2
                     else self.hologram(t))
            jac[i] = (moved - image) / step
        return self._b - image, jac

    def _descend(self,
                 residuals: Residuals,
                 start: Array,
                 size: int,
                 steps: int,
                 tolerance: float = .5) -> Solution:
        '''Levenberg-Marquardt fit whose scale of the noise is that of the
        residuals'''
        instrument = self.model.instrument
        tiny = 1e-24                            # data without noise
        values, damping = np.array(start, float), 1e-3
        largest = _LARGEST[-len(values):]
        e, jac = residuals(values, True)
        cost = size * np.log(e @ e + tiny)
        for _ in range(steps):
            assert jac is not None
            weight = size / (e @ e + tiny)
            hessian = weight * jac @ jac.T
            damped = hessian + np.diag(damping * np.diag(hessian) + 1e-9)
            step = np.linalg.solve(damped, weight * jac @ e)
            t = values + np.clip(step, -largest, largest)
            t[-2] = np.clip(t[-2], .1, self.largest)
            t[-1] = np.clip(t[-1], instrument.n_m + .001, 2.8)
            t[-3] = max(t[-3], t[-2] / instrument.magnification + 1.)
            e_new, _ = residuals(t, False)
            new = size * np.log(e_new @ e_new + tiny)
            if new < cost:
                done = cost - new < tolerance
                values, cost, damping = t, new, damping / 5.
                if done:
                    break
                e, jac = residuals(values, True)
            else:
                damping *= 8.
                if damping > 1e4:
                    break
        return Solution(values, float(cost))

    def _profile_residual(self, values: Array, coarse: bool = False) -> Array:
        p = self._profiles[coarse]
        c, s = self._axes
        m = len(p.radius)
        field = self._field(p.coordinates, *values)
        z = float(values[0])
        r = p.radius
        along = self.record(field[:, :m], r * c, r * s, z)
        # the line across: the field has no other component there
        across = self.record(field[:, m:], -r * s, r * c, z)
        model = p.along * along + (1. - p.along) * across
        return p.weight * (p.value - model)

    def fit_profile(self,
                    start: ArrayLike,
                    steps: int = 20,
                    coarse: bool = False,
                    wide: bool = False) -> Solution:
        '''Fits the radial profile.

        Parameters
        ----------
        start : array_like
            ``z_p`` [pixels], ``a_p`` [μm] and ``n_p``.
        steps : int, optional
            Most steps.  Default: 20.
        coarse : bool, optional
            Use every third ring.  Default: False.
        wide : bool, optional
            Take the derivatives over changes of the radius and the
            refractive index that are wider than the resonances of a large
            sphere, for a start that is not near the solution.
            Default: False.

        Returns
        -------
        solution : Solution
            ``z_p``, ``a_p`` and ``n_p``.
        '''
        step = np.where([False, wide, wide], _WIDE, _STEPS[2:])

        def residuals(values: Array, derivatives: bool
                      ) -> tuple[Array, Array | None]:
            e = self._profile_residual(values, coarse)
            if not derivatives:
                return e, None
            jac = np.empty((3, len(e)))
            for i in range(3):
                t = np.array(values, float)
                t[i] += step[i]
                jac[i] = (e - self._profile_residual(t, coarse)) / step[i]
            return e, jac

        size = len(self._profiles[coarse].radius)
        return self._descend(residuals, np.asarray(start), size, steps)

    def fit(self,
            start: ArrayLike,
            steps: int = 12,
            tolerance: float = .5) -> Solution:
        '''Fits all the pixels.

        Parameters
        ----------
        start : array_like
            ``x_p``, ``y_p``, ``z_p`` [pixels], ``a_p`` [μm] and ``n_p``.
        steps : int, optional
            Most steps.  Default: 12.
        tolerance : float, optional
            The fit ends when a step lowers the cost by less.  Default: 0.5.

        Returns
        -------
        solution : Solution
            All five values.
        '''
        scale = self._weight / self._count ** .5

        def residuals(values: Array, derivatives: bool
                      ) -> tuple[Array, Array | None]:
            if not derivatives:
                return (self._b - self.hologram(values)) * scale, None
            e, jac = self.linearize(values)
            return e * scale, jac * scale

        size = len(self._b)
        return self._descend(residuals,
                             np.asarray(start),
                             size,
                             steps,
                             tolerance)

    def refine(self, values: ArrayLike) -> Solution:
        '''Ends a fit with averages around its own center.

        The averages are the best around the center of the hologram, which
        the fit knows better than the caller of :meth:`load`.

        Parameters
        ----------
        values : array_like
            A solution of :meth:`fit`.

        Returns
        -------
        solution : Solution
            From a few more steps.
        '''
        values = np.asarray(values, float)
        self._average(values[0], values[1])
        return self.fit(values, 4)

    def _best_of(self, starts: Sequence[ArrayLike], keep: int
                 ) -> list[Solution]:
        '''Some steps from each start, and the best of them to the end'''
        found = [self.fit_profile(s, 6, coarse=True, wide=True)
                 for s in starts]
        found = distinct(found, .02, .03)[:keep]
        found = distinct([self.fit_profile(s.values, 20, wide=True)
                          for s in found])
        return distinct([self.fit_profile(s.values, 8) for s in found])

    def unexplained(self, values: ArrayLike) -> float:
        '''Share of the power of the radial profile that a solution leaves.

        Parameters
        ----------
        values : array_like
            ``z_p`` [pixels], ``a_p`` [μm] and ``n_p``.

        Returns
        -------
        share : float
            From 0, for a solution that leaves only noise.
        '''
        p = self._profiles[False]
        noise = len(p.value) * self._profile_noise
        e = self._profile_residual(np.asarray(values))
        power = np.sum((p.weight * (p.value - 1.)) ** 2)
        return float((e @ e - noise) / max(power - noise, 1e-12))

    def neighbors(self, values: ArrayLike
                  ) -> list[tuple[float, float, float]]:
        '''Spheres that delay the light by one wavelength more or less.

        Parameters
        ----------
        values : array_like
            ``z_p`` [pixels], ``a_p`` [μm] and ``n_p`` of a solution.

        Returns
        -------
        starts : list of tuple
            The same for starts that may lead to other solutions.
        '''
        instrument = self.model.instrument
        n_m, wavelength = instrument.n_m, instrument.wavelength
        z, a, n = np.asarray(values, float)
        delay = 2. * a * (n - n_m) / wavelength
        starts = []
        for change in (-1., 1.):
            for scale in _SCALES:
                radius = a * scale
                index = n_m + (delay + change) * wavelength / (2. * radius)
                if (.1 < radius < self.largest
                        and 1.005 * n_m < index < 2.6):
                    lowest = 1.2 * radius / instrument.magnification
                    starts.append((max(z, lowest), radius, index))
        return starts

    def search(self, starts: Sequence[ArrayLike]) -> list[Solution]:
        '''Finds the solutions of the radial profile.

        Parameters
        ----------
        starts : sequence
            ``z_p`` [pixels], ``a_p`` [μm] and ``n_p`` of each start.

        Returns
        -------
        solutions : list of Solution
            Those that are distinct, best first.
        '''
        found = self._best_of(starts, 4)
        cost = np.inf
        while (found and found[0].cost < cost - 1.
               and self.unexplained(found[0].values) > _UNEXPLAINED):
            cost = found[0].cost
            more = self._best_of(self.neighbors(found[0].values), 3)
            found = distinct([*found, *more])
        return found

    def optimize(self,
                 image: Image,
                 x_p: float,
                 y_p: float,
                 starts: Sequence[ArrayLike]) -> pd.Series:
        '''Fits the hologram of one particle.

        Parameters
        ----------
        image : numpy.ndarray, shape (ny, nx)
            Normalized image, as for :meth:`load`.
        x_p, y_p : float
            Center of the hologram [pixels], to within a pixel or so.
        starts : sequence
            ``z_p`` [pixels], ``a_p`` [μm] and ``n_p`` of each start, from an
            estimator.

        Returns
        -------
        result : pandas.Series
            As from :meth:`Optimizer.optimize
            <pylorenzmie.analysis.Optimizer.Optimizer.optimize>`: each of
            the five values and its uncertainty (``dx_p``, ...),
            ``success``, ``npix`` and ``redchi``, for the noise of the
            instrument of the model.  Also ``noise``, that of the pixels
            [background], ``signal``, the signal-to-noise ratio of the
            hologram, and ``unexplained``, the share of the power of the
            profile that the fit leaves.  The other solutions are in
            :attr:`solutions`.

        Raises
        ------
        ValueError
            If the image has too few pixels around the center.
        '''
        self.load(image, x_p, y_p)
        found = self.search(starts)[:4]
        self.solutions = distinct([self.fit([x_p, y_p, *s.values])
                                   for s in found])
        if not self.solutions:
            return pd.Series(dict(success=False, signal=self.signal))
        best = self.refine(self.solutions[0].values)
        self._measure_profile(best.values[0], best.values[1])
        self.solutions[0] = best
        found_values = map(float, best.values)
        self.model.properties = dict(
            zip(VARIABLES, found_values, strict=True))
        covariance, noise = self.uncertainty(best.values)
        result: dict[str, object] = {}
        errors = np.sqrt(np.diag(covariance))
        for i, name in enumerate(VARIABLES):
            result[name], result['d' + name] = best.values[i], errors[i]
        result['success'] = True
        result['npix'] = int(self._count)
        result['redchi'] = (noise / self.model.instrument.noise) ** 2
        result['noise'] = noise
        result['signal'] = self.signal
        result['unexplained'] = self.unexplained(best.values[2:])
        return pd.Series(result)

    # The uncertainties

    def patches(self, values: ArrayLike) -> NDArray[np.integer]:
        '''Which part of the hologram each of the averages is in.

        Parameters
        ----------
        values : array_like
            A solution, of which ``x_p`` and ``y_p`` are used.

        Returns
        -------
        patches : numpy.ndarray of int
            The direction, from 0 to 7, plus 8 for each zone of the radius,
            of which there are 3.
        '''
        x_p, y_p = np.asarray(values, float)[:2]
        dx, dy = self._x - x_p, self._y - y_p
        zone = np.digitize(np.hypot(dx, dy) / self._reach, _ZONES)
        turn = (np.arctan2(dy, dx) / np.pi + 1.) / 2.
        return (turn * _DIRECTIONS).astype(int) % _DIRECTIONS + (_DIRECTIONS
                                                                 * zone)

    def noise(self, values: ArrayLike) -> float:
        '''Root-mean-square of what a solution leaves in one pixel.

        Parameters
        ----------
        values : array_like
            A solution of :meth:`fit`.

        Returns
        -------
        noise : float
            In units of the background.
        '''
        e = (self._b - self.hologram(np.asarray(values, float))) * self._weight
        return float(np.sqrt((e @ e + self._within) / self._count))

    def uncertainty(self, values: ArrayLike) -> tuple[Array, float]:
        '''Covariance of a solution, and the noise of the pixels.

        What a fit leaves is seldom only noise: speckle and the rings of
        neighbors are the same in many pixels.  The covariance is therefore
        from the scatter among 24 parts of the hologram.

        Parameters
        ----------
        values : numpy.ndarray
            A solution of :meth:`fit`.

        Returns
        -------
        covariance : numpy.ndarray, shape (5, 5)
            Of ``x_p``, ``y_p``, ``z_p``, ``a_p`` and ``n_p``.
        noise : float
            Root-mean-square of what the fit leaves in one pixel.
        '''
        e, jac = self.linearize(values)
        e, jac = e * self._weight, jac * self._weight
        parts = (len(_ZONES) + 1) * _DIRECTIONS
        where = self.patches(values)
        inverse = np.linalg.pinv(jac @ jac.T)
        push = np.array([np.bincount(where, row * e, parts) for row in jac])
        # few parts, and five values that were fitted to them
        correction = parts / (parts - len(jac))
        covariance = inverse @ (push @ push.T) @ inverse * correction
        return covariance, float(np.sqrt((e @ e + self._within)
                                         / self._count))
