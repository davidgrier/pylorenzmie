'''Least-squares fitting of a Lorenz-Mie model to a hologram.

An :class:`Optimizer` fits the parameters of a generative model, such as a
:class:`~pylorenzmie.theory.LorenzMie.LorenzMie` calculator with a sphere, to a
normalized :class:`~pylorenzmie.analysis.Hologram.Hologram` with
:func:`scipy.optimize.least_squares`, or with
:func:`~pylorenzmie.analysis.broyden.broyden_least_squares`.  The residual of
each pixel is weighted by the noise of the instrument, so that the reduced
chi-squared of the result is near 1 when the model explains the data.  The
solver is the Levenberg-Marquardt algorithm by default.  A robust fit
(``robust = True``) uses the trust-region reflective algorithm with a Cauchy
loss, whose scale is matched to the residuals of a least-squares fit made
first (``f_scale = 'auto'``).
When the model provides an analytical Jacobian (``jac()``, as the JAX
calculator does) it is used.  A model that declares ``diff_steps``, as the
single-precision Torch calculator does, is differenced with those steps;
otherwise the solver differences numerically, with steps in proportion to the
values.

The settings ``method = 'broyden'`` select a Levenberg-Marquardt algorithm
that updates the Jacobian from the steps that it takes, and that stops when
the predicted fall of chi-squared is small (``chi2tol``).  With the default
tolerance it takes about as long as ``'lm'``, and ends at the minimum a
little more often, mostly for large spheres.  It does least squares without
limits: neither a robust loss nor ``bounds``.  It suits a calculator in
double precision; in single precision it does worse than ``'lm'``.

Which parameters are fitted is set by ``fixed`` and ``variables``.  By default
only the position, radius and refractive index of the particle are free:
the instrument, the absorption and the aberrations are fixed.  A
:class:`~pylorenzmie.analysis.Mask.Mask` can restrict the fit to a subset of
the pixels.  The result of :meth:`~Optimizer.optimize` is a table of fitted
values with their uncertainties, the number of pixels and the reduced
chi-squared.  A reduced chi-squared well above 1 means that the noise is
underestimated or that the model leaves structure in the data.

The uncertainties are scaled by the cost of the fit per degree of freedom,
which for least squares is the reduced chi-squared.  For least squares, and
for a robust fit with ``f_scale = 'auto'``, they therefore do not depend on
the value given for the noise of the instrument; with a fixed ``f_scale``
they do, a little.  They assume that the residuals of different pixels are
independent, and are too small when the residuals are correlated, as the
structure that a model does not explain usually is.
'''

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, least_squares
from scipy.linalg import svd
import pandas as pd

from pylorenzmie.lib import LMObject
from pylorenzmie.lib.lmtypes import Image, Properties, Settings
from pylorenzmie.analysis.broyden import broyden_least_squares
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.analysis.Mask import Mask
from pylorenzmie.theory import LorenzMie, Sphere
from pylorenzmie.theory.Sphere import ModelDomainError

Bounds = dict[str, tuple[float | None, float | None]]

MATCHED_SCALE = 1.5
'''``f_scale='auto'``: the scale of a robust loss, in units of the spread of
the least-squares residuals.'''

MINIMUM_SPREAD = 1e-2
'''Smallest spread of residuals, in units of the noise, that ``'auto'``
takes: data without noise would otherwise give a scale of zero.'''

RHO = {'soft_l1': lambda z: 2. * (np.sqrt(1. + z) - 1.),
       'huber': lambda z: np.where(z <= 1., z, 2. * np.sqrt(z) - 1.),
       'cauchy': np.log1p,
       'arctan': np.arctan}
'''The robust losses of scipy, as functions of the squared residual.'''

PENALTY = 1e6
'''Residual of each pixel for parameters that the model does not compute.

It is far above the residual of any fit that is worth keeping, so that a
step to such parameters is rejected, and it is finite, so that the solver
can take it.
'''


DETERMINED = 1e-6
'''Share of a combination of parameters that the data do not determine above
which a parameter is not determined either; far above rounding errors.'''


def covariance_of(values: NDArray[np.floating],
                  vectors: NDArray[np.floating],
                  weight: NDArray[np.floating],
                  keep: NDArray[np.bool_]) -> NDArray[np.floating]:
    '''The covariance from the eigenvectors of a scaled normal matrix.

    Parameters
    ----------
    values : numpy.ndarray, shape (n,)
        Eigenvalues.
    vectors : numpy.ndarray, shape (n, n)
        Eigenvectors, one to a column.
    weight : numpy.ndarray, shape (n,)
        What each parameter was multiplied by: the norm of its column of
        the Jacobian.
    keep : numpy.ndarray of bool, shape (n,)
        The eigenvalues that are above rounding errors.  The others belong
        to combinations of parameters that the data do not determine.

    Returns
    -------
    covariance : numpy.ndarray, shape (n, n)
        The variance of a parameter that the data do not determine is
        infinite.
    '''
    kept = vectors[:, keep]
    covariance = (kept / values[keep]) @ kept.T / np.outer(weight, weight)
    lost = np.any(np.abs(vectors[:, ~keep]) > DETERMINED, axis=1)
    covariance[lost, lost] = np.inf
    return covariance


def gpu_library(method: str) -> str | None:
    '''The GPU library that a calculator names in its ``method``.

    Parameters
    ----------
    method : str
        The ``method`` of a model, such as ``'torch numpy'``.

    Returns
    -------
    library : str or None
        ``'torch'`` or ``'cupy'``, or ``None`` for a calculator that
        computes on the processor.
    '''
    names = method.split()
    for library in ('torch', 'cupy'):
        if library in names:
            return library
    return None


class Optimizer(LMObject):
    '''Fit a generative light-scattering model to holographic data.

    Fits with :func:`scipy.optimize.least_squares`, or with
    :func:`~pylorenzmie.analysis.broyden.broyden_least_squares`.  The
    ``method`` class attribute must appear as a substring of the model's
    ``method`` string for the pairing to be valid (e.g. ``'numpy'`` matches
    both ``'numpy'`` and ``'cupy numpy'``).

    Parameters
    ----------
    model : LorenzMie, optional
        Generative scattering model.  Default: ``LorenzMie()``.
    mask : Mask or None, optional
        Pixel-selection mask applied to the hologram before fitting.
        ``None`` (default) uses all pixels via
        :attr:`~pylorenzmie.analysis.Hologram.Hologram.flat_data` and
        :attr:`~pylorenzmie.analysis.Hologram.Hologram.flat_coordinates`.
    robust : bool, optional
        ``True`` selects the robust Cauchy loss, with ``f_scale='auto'``
        unless *settings* give an ``f_scale``, and ``False`` standard
        least squares, replacing ``method`` and ``loss`` in *settings*
        (see :attr:`robust`).
        Default: ``None``, which leaves *settings* as they are (standard
        least squares for the default settings).
    fixed : list[str], optional
        Names of model properties held constant during fitting.
        Default: everything that is not a property of the particle (the
        instrument parameters ``wavelength``, ``magnification``, ``n_m``
        and ``noise``, and for an aberrated model the aberration
        coefficients and center), together with ``k_p`` (and ``k_s``, the
        absorption of the shell of a
        :class:`~pylorenzmie.theory.LayeredSphere.LayeredSphere`).  That
        leaves the particle's position, radius and refractive index free,
        and the thickness and index of a shell.
    settings : dict, optional
        Settings of the fit: keyword arguments of
        ``scipy.optimize.least_squares``, with the additions that
        :attr:`settings` describes.  Defaults to sensible values for
        holographic particle fitting.  The dictionary is copied.
    bounds : dict, optional
        Limits of the variables; see :attr:`bounds`.  Default: ``None``,
        no limits.
    **kwargs
        Forwarded to ``LorenzMie()`` when ``model`` is not supplied.

    Attributes
    ----------
    result : pandas.Series or None
        Fitted values and uncertainties after :meth:`optimize` has run;
        ``None`` before the first call and after a fit that failed.  It
        is that of the last fit, whatever is changed afterwards.  The
        uncertainty of a parameter that the data do not determine is
        infinite.
    metadata : pandas.Series
        Fixed model properties and optimizer settings.
    '''

    method: str = 'numpy'

    default_method: str = 'lm'
    '''The method of the default ``settings``.'''

    def __init__(self,
                 model: LorenzMie | None = None,
                 mask: Mask | None = None,
                 robust: bool | None = None,
                 fixed: list[str] | None = None,
                 settings: Settings | None = None,
                 bounds: Bounds | None = None,
                 **kwargs: Any) -> None:
        self.model = model or LorenzMie(**kwargs)
        if self.method not in self.model.method:
            raise TypeError('Model not compatible with Optimizer')
        self.mask = mask
        self.settings = settings
        self._bounds: Bounds = {}
        if bounds is not None:
            self.bounds = bounds
        if fixed is None:
            fixed = [p for p in self.model.properties
                     if p not in self.model.single().properties]
            fixed.extend(p for p in ('k_p', 'k_s')
                         if p in self.model.single().properties)
        self.fixed = fixed
        if robust is not None:
            self.robust = robust
        self._data: Image | None = None
        self._result: OptimizeResult | None = None
        self._table: pd.Series | None = None      # the summary of _result
        self._started = False
        # the point of the last evaluation, and the residuals there
        self._last: tuple[NDArray[np.floating], Image] | None = None

    @LMObject.properties.getter
    def properties(self) -> Properties:
        '''Configuration of the optimizer (settings and fixed parameters).'''
        return dict(settings=self.settings, fixed=self.fixed)

    @property
    def settings(self) -> Settings:
        '''Settings of the fit.

        These are keyword arguments of ``scipy.optimize.least_squares``,
        and are passed to it, with three additions of this class: the
        ``method`` ``'broyden'`` selects another solver, ``chi2tol``
        belongs to that solver, and an ``f_scale`` of ``'auto'`` is replaced
        by a number.

        Notes
        -----
        ``method``: ``'lm'`` (Levenberg-Marquardt, default), ``'trf'``,
        or ``'dogbox'``, the algorithms of scipy, or ``'broyden'``
        (:func:`~pylorenzmie.analysis.broyden.broyden_least_squares`).
        The optimizer of a GPU calculator has ``'device'`` too, and its
        default is ``'auto'`` (see
        :class:`~pylorenzmie.analysis.DeviceOptimizer.DeviceOptimizer`).
        Neither ``'lm'`` nor ``'broyden'`` can use a loss other than
        ``'linear'``.

        ``chi2tol``: the tolerance of ``'broyden'``, the predicted fall of
        chi-squared, in units of the reduced chi-squared, below which the
        fit stops.  Default: 1e-4.  A larger value takes fewer evaluations
        of the model, but a fit whose residuals are large, as for many real
        holograms, then stops short of its minimum.  The other methods ignore
        it, and ``'broyden'`` ignores ``ftol``, ``xtol`` and ``gtol``; it
        takes ``max_nfev`` and ``diff_step``.

        ``loss``: ``'linear'`` (standard LS), ``'cauchy'``, ``'huber'``,
        ``'soft_l1'``, or ``'arctan'``.

        ``f_scale``: the residual, in units of the noise, beyond which a
        loss other than ``'linear'`` discounts a pixel.  Without it, 1, that
        of scipy; setting :attr:`robust` selects ``'auto'``.  With
        ``'auto'``, :meth:`optimize` first fits by least
        squares from the starting values, measures the spread of those
        residuals (1.4826 times the median of their magnitudes), and fits
        with the loss from that solution, with a scale of
        :data:`MATCHED_SCALE` (1.5) times the spread.  The scale then
        follows data whose residuals are larger than the noise of the
        instrument, because of structure that the model does not explain.
        ``max_nfev`` limits each of the two fits.  The linear loss ignores
        ``'auto'``.  The ``redchi`` of such a fit is the cost of the loss
        with a scale of 1, per degree of freedom, at the solution: it does
        not depend on the scale that was matched, so it can be compared
        between fits, as ``split_redchi`` of
        :class:`~pylorenzmie.analysis.Frame.Frame` does.  The
        uncertainties come from the cost with the matched scale.

        ``x_scale``: ``'jac'`` for dynamic rescaling, or an explicit
        array of scales matched to the free parameters.

        ``diff_step``: the step of the finite differences, as a fraction
        of each value.  It applies to the parameters for which the model
        does not give a step of its own in ``diff_steps``.

        ``ftol``: the fit stops when a step lowers the sum of squares by
        less than this fraction.  That sum is about the number of pixels
        (times the reduced chi-squared), so a fit can stop short of its
        minimum by an amount that matters unless ``ftol`` is much smaller
        than the inverse of the number of pixels, and the more so when the
        model does not explain the data, because the fit then approaches
        the minimum slowly.  With the default, ``1e-7``, fits of simulated
        and example holograms nearly always ended within a tenth of their
        uncertainties of the minimum that they were approaching, which need
        not be the lowest one; with ``1e-4`` they often did not.

        ``xtol``: the fit stops when the step, or the region within which it
        may be taken, is smaller than this fraction of the size of the
        parameters.  Default: 1e-8.

        ``gtol``: the fit stops when the gradient of the cost is this small,
        by a measure that depends on the method (see
        :func:`scipy.optimize.least_squares`).  Default: 1e-6.

        ``max_nfev``: the largest number of evaluations of the residuals,
        not counting those that a Jacobian by differences takes.  A fit that
        reaches it is not successful.  Default: 2000.
        '''
        return self._settings

    @settings.setter
    def settings(self, settings: Settings | None) -> None:
        if settings is None:
            settings = {'method': self.default_method,
                        'ftol': 1e-7,
                        'xtol': 1e-8,
                        'gtol': 1e-6,
                        'loss': 'linear',
                        'max_nfev': 2000,
                        'diff_step': 1e-5,
                        'x_scale': 'jac'}
        self._settings = dict(settings)

    @property
    def bounds(self) -> Bounds:
        '''Limits of the variables, ``{name: (lower, upper)}``.

        A variable that is not named is not limited, and a limit may be
        ``None`` (or infinite) on one side.  Names are those of the model's
        properties, in the units of the properties: positions in pixels,
        the radius in um.  A name that is not a property of the model
        raises a :class:`ValueError`, and so does a lower limit that is not
        below the upper one.  Setting ``None`` removes the limits.

        Notes
        -----
        Only ``trf`` and ``dogbox`` honor limits.  When the method of
        *settings* is ``lm`` (the default), :meth:`optimize` uses ``trf``
        for as long as there are limits, and leaves *settings* as they are.
        The method ``broyden`` does not take limits: :meth:`optimize` then
        raises a :class:`ValueError`.  The starting values must lie within
        the limits.
        '''
        return dict(self._bounds)

    @bounds.setter
    def bounds(self, bounds: Bounds | None) -> None:
        checked: Bounds = {}
        for name, (lower, upper) in (bounds or {}).items():
            if name not in self.model.properties:
                raise ValueError(f'{name!r} is not a property of the model')
            low = -np.inf if lower is None else float(lower)
            high = np.inf if upper is None else float(upper)
            if not low < high:
                raise ValueError(f'bounds of {name!r}: the lower limit '
                                 f'{low:g} is not below the upper {high:g}')
            checked[name] = (low, high)
        self._bounds = checked

    @property
    def robust(self) -> bool:
        '''True if using robust (non-linear loss) optimization.

        Setting ``True`` selects the method ``'trf'`` and the Cauchy loss,
        and ``f_scale='auto'`` unless the settings give an ``f_scale``.
        Setting ``False`` selects least squares by ``'lm'``, and removes an
        ``f_scale`` of ``'auto'``.  The methods ``'auto'`` and ``'device'``
        of a GPU optimizer stay as they are.  Choosing a loss in
        :attr:`settings` leaves ``f_scale`` as it is.  Settings without a
        ``loss`` have that of scipy, which is linear.
        '''
        return self.settings.get('loss', 'linear') != 'linear'

    @robust.setter
    def robust(self, robust: bool) -> None:
        if robust:
            if self.settings.get('method') not in ('auto', 'device'):
                self.settings['method'] = 'trf'
            self.settings['loss'] = 'cauchy'
            self.settings.setdefault('f_scale', 'auto')
        else:
            if self.settings.get('method') not in ('auto', 'device'):
                self.settings['method'] = 'lm'
            self.settings['loss'] = 'linear'
            if self.settings.get('f_scale') == 'auto':
                del self.settings['f_scale']

    @property
    def fraction(self) -> float:
        '''Fraction of pixels used for fitting.

        Setting this creates a :class:`~pylorenzmie.analysis.Mask.Mask` if one
        does not exist. ``1.0`` (all pixels) when no mask is set. '''
        return 1.0 if self.mask is None else self.mask.fraction

    @fraction.setter
    def fraction(self, fraction: float) -> None:
        if self.mask is None:
            self.mask = Mask()
        self.mask.fraction = fraction

    @property
    def fixed(self) -> list[str]:
        '''Model properties held constant during fitting.

        Raises
        ------
        ValueError
            On assignment, if a name is not a property of the model.
        '''
        return self._fixed

    @fixed.setter
    def fixed(self, fixed: Sequence[str]) -> None:
        self._check_names(fixed)
        self._fixed = list(fixed)
        self._variables = [p for p in self.model.properties
                           if p not in fixed]

    @property
    def variables(self) -> list[str]:
        '''Model properties that will be optimized.

        Raises
        ------
        ValueError
            On assignment, if a name is not a property of the model.
        '''
        return self._variables

    @variables.setter
    def variables(self, variables: Sequence[str]) -> None:
        self._check_names(variables)
        self._variables = list(variables)
        self._fixed = [p for p in self.model.properties
                       if p not in variables]

    def _check_names(self, names: Sequence[str]) -> None:
        '''Raise a ValueError for a name that the model does not have.'''
        known = self.model.properties
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError('not properties of the model: '
                             + ', '.join(map(repr, unknown)))

    @property
    def result(self) -> pd.Series | None:
        '''Fitted values, uncertainties, and statistics.

        Returns ``None`` before :meth:`optimize` has been called, and after
        a fit that failed.
        Each fitted parameter ``p`` appears alongside ``d``+``p`` (its
        uncertainty).  Also includes ``success``, ``npix``, and
        ``redchi``.
        '''
        return None if self._table is None else self._table.copy()

    def _summary(self, fit: OptimizeResult) -> pd.Series:
        '''The fitted values, their uncertainties and the statistics.'''
        a = self.variables
        b = ['d' + v for v in a]
        keys = list(sum(zip(a, b, strict=True), ()))
        keys.extend('success npix redchi'.split())
        values: list[Any] = list(fit.x)
        redchi, uncertainties = self._statistics(fit)
        values = list(sum(zip(values, uncertainties, strict=True), ()))
        values.extend([fit.success, self._pixels.size, redchi])
        return pd.Series(dict(zip(keys, values, strict=True)))

    @property
    def metadata(self) -> pd.Series:
        '''Fixed model properties and optimizer settings.'''
        metadata = {key: self.model.properties[key] for key in self.fixed
                    if key in self.model.properties}
        metadata.update(self.settings)
        return pd.Series(metadata)

    def optimize(self, hologram: Hologram) -> pd.Series:
        '''Fit model to hologram.

        Parameters
        ----------
        hologram : Hologram
            Normalized hologram to fit.  When ``mask`` is ``None``
            all pixels are used; otherwise the mask subsamples the
            hologram before fitting.

        Returns
        -------
        result : pandas.Series
            Fitted values, uncertainties, and goodness-of-fit statistics.

        Raises
        ------
        ValueError
            If a starting value is outside its bounds, the settings ask
            ``'broyden'`` for what it does not do, or ``'lm'`` for a robust
            loss with ``f_scale='auto'``.
        '''
        self._result = self._table = None     # not those of an earlier fit
        settings = dict(self.settings)
        if settings.get('method') == 'broyden':
            self._check_broyden(settings)
        if self.mask is None:
            pixels = hologram.flat_data
            self.model.coordinates = hologram.flat_coordinates
        else:
            pixels, self.model.coordinates = self.mask.apply(hologram)
        self._load(pixels)
        p0 = np.array([self.model.properties[p] for p in self.variables])
        jac_params = self.model.jac_params
        if jac_params and set(self.variables) <= jac_params:
            settings['jac'] = self._analytical_jac
        elif (self.model.diff_steps
                and settings.get('jac', '2-point') == '2-point'):
            settings['jac'] = self._difference_jac
        if self._bounds:
            lower = [self._bounds.get(p, (-np.inf, np.inf))[0]
                     for p in self.variables]
            upper = [self._bounds.get(p, (-np.inf, np.inf))[1]
                     for p in self.variables]
            limits = zip(self.variables, p0, lower, upper, strict=True)
            for name, value, low, high in limits:
                if not low <= value <= high:
                    raise ValueError(f'the starting value of {name!r}, '
                                     f'{value:g}, is outside its bounds '
                                     f'({low:g}, {high:g})')
            settings['bounds'] = (lower, upper)
            if settings.get('method', 'trf') == 'lm':
                settings['method'] = 'trf'
        self._started = False
        self._last = None
        fit = self._solve(p0, settings)
        # the last evaluation may be a step of a finite difference, or one
        # that was rejected: leave the model at the fit
        self.model.properties = dict(zip(self.variables, fit.x, strict=True))
        self._result = fit
        self._table = self._summary(fit)
        return self._table.copy()

    def _solve(self,
               p0: NDArray[np.floating],
               settings: Settings) -> OptimizeResult:
        '''Run the solver from the starting values.

        The one place where a subclass puts another solver: it is called
        by :meth:`optimize` with the model, the mask and the pixels loaded
        (:meth:`_load`), the starting values of the variables, and the
        settings with the bounds and the Jacobian that :meth:`optimize`
        chose.  It leaves the model at whatever point it last evaluated.

        Parameters
        ----------
        p0 : numpy.ndarray
            Starting values of :attr:`variables`.
        settings : dict
            A copy of :attr:`settings`, which the method may change.

        Returns
        -------
        fit : scipy.optimize.OptimizeResult
            At least ``x``, the fitted values, ``fun``, the residuals,
            ``jac``, the Jacobian of the residuals (the modified one of
            scipy for a robust loss), ``cost`` and ``success``; and
            ``unit_loss``, the name or the callable of the loss, for a fit
            whose ``f_scale`` was matched to its residuals.
            :meth:`_statistics` and :meth:`_summary` read these.

        Raises
        ------
        ValueError
            If the settings ask ``'lm'`` for a robust loss with
            ``f_scale='auto'``.
        '''
        chi2tol = settings.pop('chi2tol', 1e-4)
        auto = settings.get('f_scale') == 'auto'
        if auto:
            del settings['f_scale']
        robust = settings.get('loss', 'linear') != 'linear'
        if auto and robust and settings.get('method') == 'lm':
            raise ValueError("the method 'lm' does least squares: use "
                             "'trf' for a robust loss")
        if settings.get('method') == 'broyden':
            return broyden_least_squares(self._residuals,
                                         p0,
                                         self._jacobian_at,
                                         tol=chi2tol,
                                         max_nfev=settings.get('max_nfev'))
        if auto and robust:
            p0, settings['f_scale'] = self._match_scale(p0, settings)
        fit = least_squares(self._residuals, p0, **settings)
        if auto and robust:
            fit.unit_loss = settings['loss']   # see _statistics
        return fit

    def _match_scale(self,
                     p0: NDArray[np.floating],
                     settings: Settings
                     ) -> tuple[NDArray[np.floating], float]:
        '''The least-squares solution from p0, and the matching f_scale.'''
        first = least_squares(self._residuals,
                              p0,
                              **dict(settings, loss='linear'))
        spread = 1.4826 * float(np.median(np.abs(first.fun)))
        return first.x, MATCHED_SCALE * max(spread, MINIMUM_SPREAD)

    def _check_broyden(self, settings: Settings) -> None:
        '''Raise a ValueError for what the 'broyden' method does not do.'''
        if settings.get('loss', 'linear') != 'linear':
            raise ValueError("the method 'broyden' does least squares: use "
                             "'trf' for a robust loss")
        self._check_least_squares('broyden', settings)

    def _check_least_squares(self, method: str, settings: Settings) -> None:
        '''Raise a ValueError for what the solvers of this package, and not
        of scipy, do not do.'''
        for name, usual in (('x_scale', 'jac'), ('jac', '2-point')):
            if settings.get(name, usual) != usual:
                raise ValueError(f'the method {method!r} needs {name} = '
                                 f'{usual!r}, not {settings[name]!r}')
        if self._bounds:
            raise ValueError(f'the method {method!r} does not take bounds: '
                             "use 'trf'")

    def report(self) -> str:
        '''Format fitting results as a human-readable string.

        Returns
        -------
        str
            One line per fitted parameter showing value ± uncertainty,
            followed by pixel count and reduced chi-squared.
        '''
        result = self.result
        if result is None:
            raise RuntimeError('optimize() must be called before report()')
        units = {'x_p': 'pixels', 'y_p': 'pixels', 'z_p': 'pixels',
                 'a_p': 'μm'}
        fmt = {'x_p': '.2f', 'y_p': '.2f', 'z_p': '.2f',
               'a_p': '.3f'}
        lines = []
        # each parameter is followed by its uncertainty
        for p in map(str, result.index[:-3:2]):
            val = result[p]
            err = result['d' + p]
            f = fmt.get(p, '.4f')
            suffix = f' {units[p]}' if p in units else ''
            lines.append(f'{p} = {val:{f}} ± {err:{f}}{suffix}')
        lines += [f'npixels = {result.npix:.0f}',
                  f'χ² = {result.redchi:.2f}']
        return '\n'.join(lines)

    def _analytical_jac(self, values: NDArray[np.floating]
                        ) -> NDArray[np.floating]:
        self.model.properties = dict(zip(self.variables, values, strict=True))
        J = self.model.jac()
        noise = self.model.instrument.noise
        return np.column_stack([J[p] for p in self.variables]) / noise

    def _steps(self, values: NDArray[np.floating]) -> NDArray[np.floating]:
        '''Step of the finite difference of each variable.

        The step of the model's ``diff_steps`` where there is one, and
        otherwise the fraction ``diff_step`` of the value, as scipy takes it
        (the square root of the machine precision for a value of zero).
        '''
        smallest = float(np.sqrt(np.finfo(float).eps))
        fraction = self.settings.get('diff_step')
        fraction = smallest if fraction is None else fraction
        steps = np.abs(values) * fraction
        steps[steps == 0.] = smallest
        for index, name in enumerate(self.variables):
            step = self.model.diff_steps.get(name.rstrip('0123456789'))
            if step is not None:
                steps[index] = step
        return steps

    def _jacobian_at(self,
                     values: NDArray[np.floating],
                     residuals: Image) -> NDArray[np.floating]:
        '''Jacobian at a point whose residuals are known, for 'broyden'.'''
        jac_params = self.model.jac_params
        if jac_params and set(self.variables) <= jac_params:
            return self._analytical_jac(values)
        self._last = (np.array(values, dtype=float), residuals)
        return self._difference_jac(values)

    def _difference_jac(self, values: NDArray[np.floating]
                        ) -> NDArray[np.floating]:
        '''Jacobian of the residuals by forward differences.'''
        values = np.array(values, dtype=float)
        last = self._last
        if last is not None and np.array_equal(last[0], values):
            residuals = last[1]
        else:
            residuals = self._residuals(values)
        columns = []
        for index, step in enumerate(self._steps(values)):
            moved = values.copy()
            moved[index] += step
            # a step upward leaves a bound only when the value is on it
            upper = self._bounds.get(self.variables[index],
                                     (-np.inf, np.inf))[1]
            if moved[index] > upper:
                moved[index] = values[index] - step
            columns.append((self._residuals(moved) - residuals)
                           / (moved[index] - values[index]))
        return np.column_stack(columns)

    def _load(self, pixels: Image) -> None:
        '''Take the pixels that are to be fitted.

        A subclass that forms the residuals elsewhere copies them there.
        '''
        self._data = pixels

    def _difference(self) -> Image:
        '''The model less the pixels, in units of the noise, at the
        properties that the model has.'''
        noise = self.model.instrument.noise
        return (self.model.hologram() - self._pixels) / noise

    def _not_finite(self,
                    values: NDArray[np.floating]) -> ModelDomainError:
        '''The error for starting values at which the model is not
        finite.'''
        return ModelDomainError(
            'the model is not finite at the starting values '
            + ', '.join(f'{name} = {value:g}' for name, value
                        in zip(self.variables, values, strict=True))
            + ': a sphere that is closer to the focal plane than its '
            'radius, or a value that is not a number, does this')

    def _evaluate(self,
                  values: NDArray[np.floating],
                  difference: Callable[[], Any],
                  finite: Callable[[Any], bool]) -> Any:
        '''The residuals of the model at the values, or None for a step to
        reject.

        A step of the fit can leave the range that the model computes (a
        radius of more than 50 um, say).  The starting point must be in it,
        and give residuals that are finite: the caller must correct one
        that does not, so that is an error.

        Parameters
        ----------
        values : numpy.ndarray
            Values of :attr:`variables`.
        difference : callable
            Returns the residuals at the properties that the model has.
        finite : callable
            Whether all of the residuals are finite.
        '''
        self.model.properties = dict(zip(self.variables, values, strict=True))
        try:
            residuals = difference()
        except ModelDomainError:
            if not self._started:
                raise
            return None
        if not self._started and not finite(residuals):
            raise self._not_finite(values)
        self._started = True
        return residuals

    def _residuals(self, values: NDArray[np.floating]) -> Image:
        residuals = self._evaluate(values,
                                   self._difference,
                                   lambda r: bool(np.isfinite(r).all()))
        if residuals is None:
            residuals = np.full(self._pixels.shape, PENALTY)
        self._last = (np.array(values), residuals)
        return residuals

    @property
    def _pixels(self) -> Image:
        '''The pixels that are being fitted.'''
        if self._data is None:
            raise RuntimeError('there is no data: call optimize() first')
        return self._data

    def _covariance(self, res: OptimizeResult) -> NDArray[np.floating]:
        '''Covariance of the parameters, before the scaling by the
        reduced chi-squared.

        The inverse of the Gauss-Newton matrix of the Jacobian, whose
        columns are scaled to the same norm, so that the units of the
        parameters do not matter.  Combinations of parameters with a
        singular value of zero, to rounding, are left out, and a parameter
        that takes part in one has an infinite variance: the data do not
        determine it.
        '''
        norm = np.linalg.norm(res.jac, axis=0)
        weight = np.where(norm > 0., norm, 1.)
        _, s, VT = svd(res.jac / weight, full_matrices=False)
        threshold = np.finfo(float).eps * max(res.jac.shape) * s[0]
        return covariance_of(s**2, VT.T, weight, s > threshold)

    def _statistics(self, res: OptimizeResult
                    ) -> tuple[float, NDArray[np.floating]]:
        '''Reduced chi-squared and parameter uncertainties.

        Uncertainties are square roots of the diagonal of the covariance
        matrix, estimated from the Jacobian (:meth:`_covariance`), and
        infinite for a parameter that the data do not determine.  For a fit
        with a matched scale (``res.unit_loss``), the reduced chi-squared
        that is returned is that of the loss with a scale of 1.
        '''
        ndeg = self._pixels.size - res.x.size
        redchi = 2. * res.cost / ndeg
        uncertainty = np.sqrt(redchi * np.diag(self._covariance(res)))
        loss: Any = res.get('unit_loss')    # a name, or a callable
        if loss is not None:
            squared = res.fun**2
            if isinstance(loss, str):
                rho = RHO[loss](squared)
            else:                   # a callable, as scipy takes it
                rho = loss(squared)[0]
            redchi = float(np.sum(rho)) / ndeg
        return redchi, uncertainty

    @classmethod
    def for_model(cls,
                  model: LorenzMie | None = None,
                  **kwargs: Any) -> Optimizer:
        '''The optimizer that goes with a model.

        A model whose ``method`` names a GPU library gets the optimizer of
        that library, which computes the residual on the GPU:
        :class:`~pylorenzmie.analysis.torchOptimizer.torchOptimizer` for
        ``'torch'`` and
        :class:`~pylorenzmie.analysis.cupyOptimizer.cupyOptimizer` for
        ``'cupy'``.  Any other model gets :class:`Optimizer`.  The
        solver stays that of scipy, as in every optimizer: to fit on the GPU
        set ``settings['method'] = 'device'`` of the result.

        Parameters
        ----------
        model : LorenzMie, optional
            Generative scattering model.  Default: ``LorenzMie()``.
        **kwargs
            Passed to the optimizer.

        Returns
        -------
        optimizer : Optimizer
            An instance of the class that suits the model.
        '''
        model = model or LorenzMie()
        library = gpu_library(model.method)
        if library == 'torch':
            from pylorenzmie.analysis.torchOptimizer import torchOptimizer
            return torchOptimizer(model=model, **kwargs)
        if library == 'cupy':
            from pylorenzmie.analysis.cupyOptimizer import cupyOptimizer
            return cupyOptimizer(model=model, **kwargs)
        return Optimizer(model=model, **kwargs)

    @classmethod
    def example(cls,
                verbose: bool = False,
                **kwargs: Any) -> None:  # pragma: no cover
        from time import perf_counter

        shape = (201, 201)
        model = LorenzMie()
        model.coordinates = model.meshgrid(shape)
        sphere = model.single(Sphere)
        sphere.a_p = 0.75
        sphere.n_p = 1.42
        sphere.r_p = [100., 100., 225.]
        print(cls.__name__ + ' example:')
        print('* Ground truth:')
        print(model.particle)
        noise = model.instrument.noise * np.random.normal(size=shape)
        data = model.hologram().reshape(shape) + noise
        hologram = Hologram(data)
        a = cls(model=model, **kwargs)
        settings = a.settings
        settings['method'] = 'trf'
        settings['loss'] = 'cauchy'
        settings['ftol'] = 1e-3
        settings['xtol'] = None
        settings['gtol'] = None
        if verbose:
            settings['verbose'] = 2
        start = perf_counter()
        a.optimize(hologram)
        print(f'Time to optimize: {perf_counter()-start:.1e} s')
        print('* Fitting results:')
        print(a.report())


if __name__ == '__main__':  # pragma: no cover
    Optimizer.example()
