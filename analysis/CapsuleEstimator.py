'''Estimate the shape and pose of a spherocylinder from its hologram.

A rod-like cell has a shape (radius, length and index) and a pose (position
and orientation), and one hologram constrains them only up to valleys: a
radius, a length and an index that compensate one another, and the sign of
the tilt, because a cell inclined toward the camera and one inclined away
make nearly the same hologram.  :class:`CapsuleEstimator` finds the minimum
in stages, and measures how well the sign is determined.

1. The effective sphere: position, radius and index of the sphere that fits
   best.
2. Seeds: for each of several lengths, the capsule that has the polarizability
   of the effective sphere, and a grid of orientations, on a subsample of the
   pixels.  The best seed of each sign of the tilt is kept.
3. Each seed is refined with the pose first, then the length, then the
   radius and the index, on a quarter of the pixels, and finally all
   together on all of them.
4. The better of the two is challenged by its mirror state (the tilt with
   the opposite sign, the shape held fixed): the difference of the
   chi-squared values is the evidence for the sign.  The opposite tilt is
   held while the rest of the pose adapts, because a fit in which it is free
   often returns to the first state, and says nothing about the sign.  A
   challenge that fits better takes the place of the first state.

A second seed strategy (the capsule of the volume of the effective sphere)
serves cells seen nearly end-on, and runs in full only when the first misses
the noise level.

See Also
--------
~pylorenzmie.analysis.CapsuleTracker.CapsuleTracker : follow a cell through
    a sequence of holograms.

Notes
-----
The fit of a model of the hologram to the data follows the Lorenz-Mie
analysis of colloidal spheres (references 1 and 2), and that of a
spherocylinder to the hologram of a swimming *E. coli* (reference 3).  The
stages, the seeds from the polarizability of the effective sphere and the
test of the sign of the tilt with the mirror state are developed for this
package: we know of no published description of them.  The prior index of
1.39 is the upper end of the range of 1.36 to 1.39 that reference 3 gives
for *E. coli* in water at 660 nm.  The index of the cells depends on the
wavelength: the T-matrix analysis of their extinction (reference 4) gives
1.395 at 660 nm, 1.400 at 532 nm and 1.405 at 447 nm, from 1.3864 +
3631/lambda^2 + 2.0e7/lambda^4 with lambda in nm.  The prior is a starting
value, and the refinement moves the index.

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
4. A. E. Balaev, K. N. Dvoretski and V. A. Doubrovski, "Determination of
   refractive index of rod-shaped bacteria from spectral extinction
   measurements," *Proceedings of SPIE* **5068**, 375-380 (2003).
   The refractive index of *E. coli* K12 from the T-matrix analysis of its
   extinction: 1.397 at 589 nm, and rising toward short wavelengths.
'''

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import time
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from pylorenzmie.analysis.BaseEstimator import BaseEstimator
from pylorenzmie.analysis.DEEstimator import DEEstimator
from pylorenzmie.analysis.Estimator import Estimator
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.analysis.Mask import Mask
from pylorenzmie.analysis.Optimizer import Optimizer
from pylorenzmie.lib.lmtypes import Properties
from pylorenzmie.theory import AberratedLorenzMie, LorenzMie
from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
    AberratedTMatrixLorenzMie)
from pylorenzmie.theory.LorenzMie import LorenzMie as BaseLorenzMie
from pylorenzmie.theory.Sphere import ModelDomainError
from pylorenzmie.theory.Spherocylinder import canonical, director
from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie

#: Parameters of the position and the orientation.
POSE = ['x_p', 'y_p', 'z_p', 'theta', 'phi']
#: Parameters of the shape.
SHAPE = ['a_p', 'l_p', 'n_p']

_SPHERE = ['x_p', 'y_p', 'z_p', 'a_p', 'n_p']
#: Starting heights of the effective sphere, relative to the estimate.
_HEIGHTS = (1., 0.7, 0.5, 1.4, -1., -0.7, -0.5, -1.4)

#: How far from a fit the last stage starts again: the factor of the radius,
#: and the change of an aberration, in wavelengths.
_NUDGE = 1.1
_NUDGE_ABERRATION = 0.3

#: Fall of chi-squared for which another round of them is worth its time.
_GAIN = 10.

#: Number of pixels that the seed grid uses, about, in a large region.
_SEED_PIXELS = 400
#: Index above which an effective sphere is not that of a cell.
_MAX_INDEX = 1.6
_THETAS = np.radians(np.arange(-90., 91., 15.))
_PHIS = np.radians(np.arange(-75., 91., 15.))      # (-90, 90]


def number(value: Any) -> float:
    '''A value of a table of properties or of a fit as a float.

    The tables hold values of several types, which a type checker cannot
    narrow; the ones that this module reads are numbers.

    Parameters
    ----------
    value : float or numpy.floating
        The value.

    Returns
    -------
    number : float
    '''
    return float(value)


def capsule_volume(a: float, length: float) -> float:
    '''Volume of a spherocylinder.

    Parameters
    ----------
    a : float
        Radius, in μm.
    length : float
        Straight length, in μm.

    Returns
    -------
    volume : float
        In μm³.
    '''
    return float(np.pi * a * a * length + 4. / 3. * np.pi * a**3)


def capsule_radius(volume: float, length: float) -> float:
    '''Radius of the spherocylinder of a straight length and a volume.

    Parameters
    ----------
    volume : float
        In μm³.
    length : float
        Straight length, in μm.

    Returns
    -------
    a : float
        Radius, in μm.

    Raises
    ------
    ValueError
        If no radius has the volume.
    '''
    if not volume > 0.:
        raise ValueError(f'the volume {volume:g} must be positive')
    upper = (3. * volume / (4. * np.pi))**(1. / 3.) + 1e-9
    root = brentq(lambda a: capsule_volume(a, length) - volume, 1e-3, upper)
    return float(cast(float, root))


def nearer(pose: dict, one: dict, other: dict) -> bool:
    '''Whether the axis of a cell is nearer to one direction than to another.

    Parameters
    ----------
    pose, one, other : dict
        Each has the angles ``theta`` and ``phi`` of an axis.

    Returns
    -------
    nearer : bool
        True if the axis of ``pose`` is nearer to that of ``one``.
    '''
    axis, first, second = (director(p['theta'], p['phi'])
                           for p in (pose, one, other))
    return bool(abs(axis @ first) > abs(axis @ second))


@dataclass
class Candidate:
    '''A fit of a hologram with a spherocylinder.

    Attributes
    ----------
    sign : int
        Sign of the seed's tilt, +1 or -1.
    params : dict
        The fitted properties, with ``theta`` and ``phi`` in canonical form
        (see :func:`~pylorenzmie.theory.Spherocylinder.canonical`).
    redchi : float
        Reduced chi-squared.
    chi2 : float
        Chi-squared.
    errors : dict
        Uncertainties of the parameters that the last stage varied.
    accuracy : float or None
        Estimate of the error of the field from the truncation of the
        T-matrix.
    stages : list of tuple
        The name and the reduced chi-squared after each stage.
    '''

    sign: int
    params: dict
    redchi: float = np.nan
    chi2: float = np.nan
    errors: dict = field(default_factory=dict)
    accuracy: float | None = None
    stages: list = field(default_factory=list)


@dataclass
class CapsuleResult:
    '''What :meth:`CapsuleEstimator.estimate` found.

    Attributes
    ----------
    best : Candidate
        The best fit.
    mirror : Candidate
        The fit of the mirror state, with the shape of ``best``.
    dchi2 : float
        Chi-squared of ``mirror`` minus that of ``best``.  A large positive
        value says that the sign of the tilt is determined: about 20 is
        significant at the noise of a good hologram.  It is undetermined
        near zero tilt and near end-on.
    sphere : dict
        The effective sphere.
    seconds : float
        Time taken.
    '''

    best: Candidate
    mirror: Candidate
    dchi2: float
    sphere: dict
    seconds: float


def subset_optimizer(model: BaseLorenzMie,
                     free: Sequence[str],
                     excluded: np.ndarray,
                     fraction: float = 1.) -> Optimizer:
    '''An optimizer on a random part of the pixels, the same at every call.

    Parameters
    ----------
    model : LorenzMie
        The calculator to fit.
    free : sequence of str
        The properties that vary; every other one is fixed.
    excluded : numpy.ndarray of bool
        Pixels that take no part.
    fraction : float
        Fraction of the other pixels to fit. Default: 1.

    Returns
    -------
    Optimizer
        The optimizer.
    '''
    mask = None
    if fraction < 1. or excluded.any():
        mask = Mask(fraction=fraction, seed=0, exclude=excluded)
    # the optimizer types its model as the calculator that
    # ``pylorenzmie.theory`` exports, which a calculator subclasses
    optimizer = Optimizer(model=cast(LorenzMie, model), mask=mask)
    optimizer.fixed = [p for p in model.properties if p not in free]
    return optimizer


@dataclass(eq=False)
class CapsuleEstimator(BaseEstimator):
    '''Estimate the position, orientation and shape of a rod.

    Inherits from :class:`~pylorenzmie.analysis.BaseEstimator.BaseEstimator`.

    Parameters
    ----------
    model : TMatrixLorenzMie
        Supplies the instrument and, if it is an
        :class:`~pylorenzmie.theory.AberratedTMatrixLorenzMie.AberratedTMatrixLorenzMie`,
        the aberrations.  Its particle is not changed.
    lengths : tuple of float, optional
        Straight lengths of the seeds, in μm.
        Default: 0.5 to 3 in steps of 0.5.
    n_prior : float, optional
        Index of the seeds of the first strategy, the one of a bacterium.
        The fit varies it. Default: 1.39.
    subsample : int, optional
        The seed grid uses every ``subsample``-th pixel in each direction,
        or fewer in a region that is larger than 80 x 80 pixels: the grid
        has 1,600 holograms, and only chooses where the fits start.
        Default: 4.
    early_fraction : float, optional
        Fraction of the pixels of the early stages of the refinement.
        Default: 0.25.
    sigmas : float, optional
        A reduced chi-squared above ``1 + sigmas sqrt(2 / npix)`` is not at
        the noise level, and the estimator tries harder, until fits from
        different seeds agree. Default: 3.
    vary : tuple of str, optional
        Aberrations of the model that the fit varies with the shape, from
        their values in ``model``: ``('spherical',)`` for a microscope whose
        spherical aberration is not known.  The estimate then has them.
        Default: none.
    check : callable, optional
        Called with no arguments before every hologram that the estimate
        computes.  A caller that wants to stop the estimate (a program that
        runs it in a thread) raises an exception from it.  Default: none.
    progress : callable, optional
        Called with a short description of each step of the estimate as it
        begins.  Default: none.

    Attributes
    ----------
    result : CapsuleResult or None
        Everything about the last estimate.

    Notes
    -----
    The noise of the image is that of ``model.instrument``, which the
    chi-squared needs.  The estimate takes 10 to 30 s for 80 x 80 pixels.
    The model refuses cells longer than about 4 μm overall (see
    :class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie`).

    The quality of the result is in ``result``: the reduced chi-squared of
    ``best`` should be near 1, and ``dchi2`` says how well the sign of the
    tilt is determined.
    '''

    model: TMatrixLorenzMie
    lengths: tuple[float, ...] = (0.5, 1., 1.5, 2., 2.5, 3.)
    n_prior: float = 1.39
    subsample: int = 4
    early_fraction: float = 0.25
    sigmas: float = 3.
    vary: tuple[str, ...] = ()
    check: Callable[[], None] | None = None
    progress: Callable[[str], None] | None = None

    def __post_init__(self) -> None:
        self.result: CapsuleResult | None = None
        self._fits = 0          # refinements of this estimate
        self._lowest = np.inf   # reduced chi-squared of the best of them

    def _report(self, step: str) -> None:
        if self.progress is not None:
            self.progress(step)

    @BaseEstimator.properties.getter
    def properties(self) -> Properties:
        '''Properties of the best fit of the last estimate.'''
        if self.result is None:
            return {}
        return dict(self.result.best.params)

    # ------------------------------------------------------------------

    def estimate(self, hologram: Hologram) -> pd.Series:
        '''Fit a hologram with a spherocylinder.

        Parameters
        ----------
        hologram : Hologram
            Normalized hologram crop of one cell.

        Returns
        -------
        result : pandas.Series
            The properties of the best fit: position, shape and
            orientation (in canonical form), and the aberrations that
            ``vary`` names.  The reduced chi-squared and
            the evidence for the sign are in :attr:`result`.

        Raises
        ------
        ValueError
            If ``vary`` names an aberration that the model does not have.
        RuntimeError
            If no fit succeeded, because every shape that was tried is
            beyond what the model computes.
        '''
        start = time.perf_counter()
        instrument = self.model.instrument
        unknown = set(self.vary) - set(self._aberrations())
        if unknown:
            raise ValueError(f'the model has no aberrations {sorted(unknown)}')
        self._fits, self._lowest = 0, np.inf
        self._report('looking for the height')
        sphere = self._effective_sphere(hologram)
        usable = int(np.sum(~self._excluded(hologram)))
        threshold = 1. + self.sigmas * np.sqrt(2. / usable)
        best: Candidate | None = None
        settled = False
        for mode in ('prior', 'volume'):
            self._report('trying orientations')
            seeds = self._seeds(hologram, sphere, mode)
            order = sorted(seeds, key=lambda sign: seeds[sign]['chi2'])
            if best is not None and best.redchi <= threshold:
                # the other seed strategy gets one refinement, as a
                # cross-check of a fit at the noise level
                order = order[:1]
            earlier = best
            for sign in order:
                try:
                    fit = self._refine(hologram, sphere, seeds[sign], sign)
                except ModelDomainError:
                    continue            # the model cannot compute the seed
                settled = earlier is not None and self._agree(fit, earlier)
                if best is None or fit.redchi < best.redchi:
                    best = fit
                if settled or best.redchi <= threshold:
                    break
            self.logger.debug('seed mode %s: redchi %.4f',
                              mode,
                              np.inf if best is None else best.redchi)
        if best is not None and not settled:
            best = self._restarts(hologram, best, threshold, instrument.n_m)
        if best is None:
            raise RuntimeError('no spherocylinder fits the hologram')
        best = self._polish(hologram, best)
        self._report('testing the opposite tilt')
        best, mirror = self._challenge(hologram, best)
        self.result = CapsuleResult(best=best,
                                    mirror=mirror,
                                    dchi2=mirror.chi2 - best.chi2,
                                    sphere=sphere,
                                    seconds=time.perf_counter() - start)
        return pd.Series(best.params)

    # ------------------------------------------------------------------

    def _aberrations(self) -> dict[str, float]:
        '''The aberrations of the model: none for a plain calculator.'''
        model = self.model
        others = {*model.single().properties, *model.instrument.properties}
        return {name: number(value)
                for name, value in model.properties.items()
                if name not in others}

    def _calculator(self,
                    coordinates: Any,
                    sphere: bool = False) -> Any:
        '''A calculator with the instrument and the aberrations of the model.

        Parameters
        ----------
        coordinates : numpy.ndarray
            Pixel coordinates.
        sphere : bool, optional
            For a sphere rather than for a rod. Default: False.
        '''
        aberrations = self._aberrations()
        if aberrations:
            cls = AberratedLorenzMie if sphere else AberratedTMatrixLorenzMie
        else:
            cls = LorenzMie if sphere else TMatrixLorenzMie
        return self._checked(cls)(coordinates=coordinates,
                                  instrument=self.model.instrument,
                                  **aberrations)

    def _checked(self, cls: type) -> type:
        '''The calculator class, or a subclass of it that calls
        :attr:`check` before each hologram.'''
        check = self.check
        if check is None:
            return cls

        class Checked(cls):
            def hologram(self, **kwargs: Any) -> Any:
                check()
                return super().hologram(**kwargs)

        return Checked

    def _excluded(self, hologram: Hologram) -> np.ndarray:
        '''Pixels that take no part: saturated, not finite, or excluded.'''
        excluded = np.array(hologram.excluded, dtype=bool)
        if self.exclude is not None:
            excluded |= np.asarray(self.exclude, dtype=bool)
        return excluded

    def _model(self, hologram: Hologram, params: dict) -> TMatrixLorenzMie:
        '''A calculator of this instrument, on the pixels of a hologram,
        with the order of the partial waves chosen for the shape.'''
        model = self._calculator(hologram.flat_coordinates)
        model.properties = params
        model.fix_order()
        return model

    def _computable(self, hologram: Hologram, params: dict
                    ) -> TMatrixLorenzMie:
        '''A calculator for the shape of ``params``, shortened if needed.

        A seed that the model refuses (its field does not converge, see
        :attr:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie.max_error`)
        is made 10% shorter, up to ten times; ``params`` holds the length
        that the calculator has.

        Raises
        ------
        ModelDomainError
            If no length down to a third of the seed is computable.
        '''
        for _ in range(10):
            try:
                return self._model(hologram, params)
            except ModelDomainError:
                params['l_p'] *= 0.9
        raise ModelDomainError('the seed cannot be made computable')

    def _optimizer(self,
                   model: BaseLorenzMie,
                   hologram: Hologram,
                   free: list[str],
                   fraction: float = 1.) -> Optimizer:
        '''An optimizer that varies exactly ``free``, on a fixed random
        ``fraction`` of the usable pixels.'''
        return subset_optimizer(model,
                                free,
                                self._excluded(hologram),
                                fraction)

    def _effective_sphere(self, hologram: Hologram) -> dict:
        '''Position, radius and index of the sphere that fits best.

        The profile gives a height above the focal plane.  The fit starts
        from it, from some multiples of it, and from the same heights below
        the plane, where the contrast of a cell is inverted.
        '''
        instrument = self.model.instrument
        estimator = Estimator(instrument=instrument, n_p=1.4)
        estimator.center = self.center
        estimator.max_shift = self.max_shift
        estimate = estimator.estimate(hologram)
        model = self._calculator(hologram.flat_coordinates, sphere=True)
        if not np.all(np.isfinite([estimate[k] for k in _SPHERE])):
            # the profile of a small or noisy crop may not give a height:
            # search the pixels instead
            search = DEEstimator(model=model,
                                 fraction=0.2,
                                 seed=0,
                                 exclude=self.exclude)
            estimate = search.estimate(hologram)
        start = {k: number(estimate[k]) for k in _SPHERE}
        optimizer = self._optimizer(model, hologram, _SPHERE)
        spheres = []
        for factor in _HEIGHTS:
            model.properties = {**start, 'z_p': factor * start['z_p']}
            try:
                fit = optimizer.optimize(hologram)
            except ModelDomainError:
                continue
            if number(fit['n_p']) > _MAX_INDEX:
                # the fit has shrunk the cell to a speck, of which the data
                # determine only the polarizability: start from the sphere of
                # the index of a cell that has it, and keep that index
                speck, cell = (((n / instrument.n_m)**2 - 1.)
                               / ((n / instrument.n_m)**2 + 2.)
                               for n in (number(fit['n_p']), self.n_prior))
                a_p = number(fit['a_p']) * (speck / cell)**(1. / 3.)
                model.properties = {**start,
                                    'z_p': number(fit['z_p']),
                                    'a_p': a_p,
                                    'n_p': self.n_prior}
                place = self._optimizer(model,
                                        hologram,
                                        [k for k in _SPHERE if k != 'n_p'])
                try:
                    fit = place.optimize(hologram)
                except ModelDomainError:
                    continue
            sphere = {k: number(model.properties[k]) for k in _SPHERE}
            sphere['redchi'] = number(fit['redchi'])
            spheres.append(sphere)
        if not spheres:
            raise RuntimeError('no sphere could be fitted to the hologram')
        # a cell on one side of the focal plane looks like a sphere of an
        # index below that of the medium on the other
        dense = [s for s in spheres if s['n_p'] > instrument.n_m]
        sphere = min(dense or spheres, key=lambda s: s['redchi'])
        self.logger.debug('effective sphere: %s', sphere)
        return sphere

    def _seeds(self,
               hologram: Hologram,
               sphere: dict,
               mode: str) -> dict[int, dict]:
        '''Best orientation and length of each sign of the tilt.

        Parameters
        ----------
        mode : {'prior', 'volume'}
            ``'prior'``: the seed has the excess polarizability of the
            effective sphere at the index ``n_prior``, which suits a cell
            that is nearly in the imaging plane (it looks like a large
            sphere of a low index).  ``'volume'``: the volume of the
            effective sphere at its index, which suits a cell seen
            nearly end-on.
        '''
        instrument = self.model.instrument
        shape = hologram.data.shape
        pixels = np.arange(hologram.data.size).reshape(shape)
        # as many pixels for a large region as for one of 80 x 80
        step = max(self.subsample,
                   round(np.sqrt(hologram.data.size / _SEED_PIXELS)))
        pixels = pixels[::step, ::step].ravel()
        pixels = pixels[~self._excluded(hologram).ravel()[pixels]]
        coordinates = np.ascontiguousarray(hologram.flat_coordinates[:,
                                                                     pixels])
        data = hologram.flat_data[pixels]
        model = self._calculator(coordinates)
        n_m = instrument.n_m
        if mode == 'prior':
            n_p = self.n_prior
            volume = (4. / 3. * np.pi * sphere['a_p']**3
                      * (sphere['n_p'] - n_m) / (n_p - n_m))
        else:
            n_p = max(sphere['n_p'], n_m + 0.01)
            volume = 4. / 3. * np.pi * sphere['a_p']**3
        k = instrument.wavenumber(scaled=False)
        best: dict[int, dict] = {}
        for length in self.lengths:
            try:
                a = capsule_radius(volume, length)
            except ValueError:
                continue
            kr = k * (a + length / 2.)
            if kr > model.max_size - 4.:
                continue
            model.fixed_nmax = min(int(kr) + 8, 30)
            for theta in _THETAS:
                for phi in _PHIS:
                    if abs(abs(theta) - np.pi / 2.) < 1e-9 \
                            and phi != _PHIS[0]:
                        continue                  # end-on: phi is moot
                    model.properties = {'x_p': sphere['x_p'],
                                                 'y_p': sphere['y_p'],
                                                 'z_p': sphere['z_p'],
                                                 'a_p': a,
                                                 'l_p': length,
                                                 'n_p': n_p,
                                                 'theta': theta,
                                                 'phi': phi}
                    try:
                        residual = (model.hologram() - data) \
                            / instrument.noise
                    except ModelDomainError:
                        continue
                    chi2 = float(np.sum(residual**2))
                    sign = 1 if theta >= 0 else -1
                    if sign not in best or chi2 < best[sign]['chi2']:
                        best[sign] = {'chi2': chi2, 'a_p': a, 'l_p': length,
                                      'theta': theta, 'phi': phi,
                                      'n_p': n_p}
        return best

    def _refine(self,
                hologram: Hologram,
                sphere: dict,
                seed: dict,
                sign: int,
                first_stage: int = 0) -> Candidate:
        '''Refine a seed in stages: pose, then length, then radius and index.

        The early stages use a fraction of the pixels, and the last stage,
        all of them with every parameter free, polishes.

        Raises
        ------
        ModelDomainError
            If the model cannot compute the seed or the shape that the fit
            ends at.
        '''
        params = {'x_p': sphere['x_p'], 'y_p': sphere['y_p'],
                  'z_p': sphere['z_p'], 'a_p': seed['a_p'],
                  'l_p': seed['l_p'], 'n_p': seed['n_p'],
                  'theta': seed['theta'], 'phi': seed['phi']}
        aberrations = self._aberrations()
        for name in self.vary:
            params[name] = seed.get(name, aberrations[name])
        model = self._computable(hologram, params)
        self._fits += 1
        self._report(f'fit {self._fits}'
                     + (f', best reduced χ² so far {self._lowest:.2f}'
                        if np.isfinite(self._lowest) else ''))
        candidate = Candidate(sign=sign,
                              params=params,
                              accuracy=model.accuracy)
        early = self.early_fraction
        everything = POSE + SHAPE + list(self.vary)
        stages = (('pose', POSE, early),
                  ('+ length', POSE + ['l_p'], early),
                  ('+ radius, index', everything, early),
                  ('polish', everything, 1.))
        npix = 0
        for name, free, fraction in stages[first_stage:]:
            try:
                optimizer = self._optimizer(model, hologram, free, fraction)
                fit = optimizer.optimize(hologram)
            except ModelDomainError:
                break
            npix = int(number(fit['npix']))
            candidate.stages.append((name, number(fit['redchi'])))
            candidate.params = {k: number(model.properties[k])
                                for k in params}
            candidate.redchi = number(fit['redchi'])
            candidate.errors = {k: number(fit['d' + k]) for k in free
                                if 'd' + k in fit}
            self.logger.debug('sign %+d %s: redchi %.4f',
                              sign,
                              name,
                              candidate.redchi)
        if npix:
            candidate.chi2 = candidate.redchi * (npix - len(candidate.errors))
            self._lowest = min(self._lowest, candidate.redchi)
        else:
            candidate.chi2 = np.inf
        theta, phi = canonical(candidate.params['theta'],
                               candidate.params['phi'])
        candidate.params['theta'], candidate.params['phi'] = theta, phi
        # the order of the partial waves was chosen for the seed: a shape
        # that the fit has reached may be one that the model refuses
        candidate.accuracy = self._model(hologram, candidate.params).accuracy
        return candidate

    @staticmethod
    def _agree(one: Candidate, other: Candidate) -> bool:
        '''Whether two fits are equally good, to one part in a thousand.

        Fits from different seeds that agree have found the minimum.  This
        does not depend on the noise, which a hologram can exceed in ways
        that the model does not describe, such as an uneven background.
        '''
        return bool(np.isclose(one.redchi, other.redchi, rtol=1e-3, atol=0.))

    def _restarts(self,
                  hologram: Hologram,
                  candidate: Candidate,
                  threshold: float,
                  n_m: float) -> Candidate:
        '''Restart along the degeneracy of the radius and the index.

        A reduced chi-squared well above 1 (the noise is known) means a
        shallow valley, in which ``(n - n_m) V`` is constant.
        '''
        for _ in range(2):
            if candidate.redchi <= threshold:
                break
            start = candidate
            for factor in (1.2, 1. / 1.2):
                p0 = dict(candidate.params)
                volume = capsule_volume(p0['a_p'], p0['l_p'])
                p0['a_p'] *= factor
                scaled = volume / capsule_volume(p0['a_p'], p0['l_p'])
                p0['n_p'] = n_m + (p0['n_p'] - n_m) * scaled
                place = {k: p0[k] for k in ('x_p', 'y_p', 'z_p')}
                try:
                    fit = self._refine(hologram,
                                       place,
                                       p0,
                                       candidate.sign,
                                       first_stage=2)
                except ModelDomainError:
                    continue
                if fit.redchi < candidate.redchi:
                    candidate = fit
                if candidate.redchi <= threshold:
                    break
            if self._agree(candidate, start):
                break                   # another round would repeat this one
        return candidate

    def _polish(self, hologram: Hologram, best: Candidate) -> Candidate:
        '''Repeat the last stage until it no longer improves the fit.

        A fit can stop short in the valley of the shape, and still be close
        enough to the noise level to be accepted.  The stage therefore starts
        from the fit and from places on either side of it, along the valley.
        '''
        for _ in range(3):
            before = best.chi2
            for start in (best.params, *self._nudges(best.params)):
                try:
                    fit = self._refine(hologram,
                                       start,
                                       start,
                                       best.sign,
                                       first_stage=3)
                except ModelDomainError:
                    continue
                if fit.chi2 < best.chi2:
                    fit.stages = best.stages + fit.stages
                    best = fit
            if not before - best.chi2 > _GAIN:
                break
        return best

    def _nudges(self, params: dict) -> list[dict]:
        '''Places on either side of a fit: another radius at the same excess
        polarizability, and other aberrations if they vary.'''
        n_m = self.model.instrument.n_m
        volume = capsule_volume(params['a_p'], params['l_p'])
        places = []
        for factor in (_NUDGE, 1. / _NUDGE):
            a_p = factor * params['a_p']
            scaled = volume / capsule_volume(a_p, params['l_p'])
            places.append({**params,
                           'a_p': a_p,
                           'n_p': n_m + (params['n_p'] - n_m) * scaled})
        for name in self.vary:
            places.extend({**params, name: params[name] + step}
                          for step in (_NUDGE_ABERRATION, -_NUDGE_ABERRATION))
        return places

    def _challenge(self,
                   hologram: Hologram,
                   best: Candidate) -> tuple[Candidate, Candidate]:
        '''The best fit and that of the opposite tilt.

        A fit from the mirror state that is better than ``best``, wherever it
        ends, is refined and takes its place.
        '''
        for _ in range(3):
            mirror, free = self._mirror(hologram, best)
            better = min(mirror, free, key=lambda fit: fit.chi2)
            if better.chi2 > best.chi2 or self._agree(better, best):
                break
            try:
                fit = self._refine(hologram,
                                   better.params,
                                   better.params,
                                   better.sign,
                                   first_stage=2)
            except ModelDomainError:
                break
            if fit.chi2 > best.chi2:
                break
            best = fit
        else:
            mirror, _ = self._mirror(hologram, best)
        if mirror.chi2 < best.chi2:
            best, mirror = mirror, best
        return best, mirror

    def _mirror(self,
                hologram: Hologram,
                best: Candidate) -> tuple[Candidate, Candidate]:
        '''Fits from the opposite tilt, with the shape of ``best``.

        The opposite tilt is held while the rest of the pose adapts, and is
        then set free.  It may return to ``best``, and the mirror state is
        then the one whose tilt was held.

        Returns
        -------
        mirror : Candidate
            The best fit with the opposite tilt.
        free : Candidate
            Where the fit went when the tilt was free.
        '''
        params = dict(best.params)
        params['theta'] = -params['theta']
        model = self._model(hologram, params)
        held = self._pose(model,
                          hologram,
                          [name for name in POSE if name != 'theta'])
        free = self._pose(model, hologram, POSE)
        if nearer(free.params, best.params, held.params):
            return held, free
        return free, free

    def _pose(self,
              model: TMatrixLorenzMie,
              hologram: Hologram,
              names: list[str]) -> Candidate:
        '''Fit part of the pose from the state of the model.'''
        fit = self._optimizer(model, hologram, names).optimize(hologram)
        params = {k: number(model.properties[k])
                  for k in [*POSE, *SHAPE, *self.vary]}
        params['theta'], params['phi'] = canonical(params['theta'],
                                                   params['phi'])
        redchi = number(fit['redchi'])
        return Candidate(sign=-1 if params['theta'] < 0. else 1,
                         params=params,
                         redchi=redchi,
                         chi2=redchi * (int(number(fit['npix'])) - len(names)),
                         accuracy=model.accuracy)
