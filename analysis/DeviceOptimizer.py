'''Least-squares fitting with the whole fit on a GPU.

:class:`DeviceOptimizer` is the part of the optimizers of the GPU
calculators that does not depend on the library of the GPU.  It computes the
residual on the device, and with the method ``'device'`` it runs the solver of
:func:`~pylorenzmie.analysis.devicelm.device_least_squares` on the device
too.  A subclass says how to copy the pixels to the device, how to form the
hologram there, and which operations the arrays have:
:class:`~pylorenzmie.analysis.cupyOptimizer.cupyOptimizer` for CuPy and
:class:`~pylorenzmie.analysis.torchOptimizer.torchOptimizer` for PyTorch.
'''

from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.optimize import OptimizeResult

from pylorenzmie.analysis.devicelm import (ArrayOps, Refine,
                                           device_least_squares,
                                           matched_scale)
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.analysis.Optimizer import (MATCHED_SCALE, MINIMUM_SPREAD,
                                            PENALTY, Optimizer)
from pylorenzmie.lib.lmtypes import Image, Settings
from pylorenzmie.theory.Sphere import ModelDomainError

AUTO_THRESHOLD = 20000
'''Fewest pixels for which ``method='auto'`` fits on the device.  Below it
the device is no faster than the solver of scipy (measured on an Apple M1
Pro; on a TITAN RTX it is no faster for 10,000 pixels or fewer and 2 to 6
times faster for 40,000 or more).'''

DEVICE_SETTINGS = ('method', 'loss', 'f_scale', 'ftol', 'xtol', 'gtol',
                   'max_nfev', 'diff_step', 'x_scale', 'jac')
'''The settings that the method ``'device'`` takes.'''


class DeviceOptimizer(Optimizer):
    '''Optimizer with the residual, and optionally the solver, on a GPU.

    Subclass of :class:`~pylorenzmie.analysis.Optimizer.Optimizer`.  The
    solver is that of scipy by default: only the residual is computed on the
    device, and each residual vector is copied to the processor.  With
    ``settings['method'] = 'device'`` the whole fit runs on the device, with
    :func:`~pylorenzmie.analysis.devicelm.device_least_squares`, and only the
    normal equations of a few parameters come back.  The solver does least
    squares or a Cauchy loss (``loss='cauchy'``, with ``f_scale`` a number or
    ``'auto'``) with ``ftol``, ``xtol``, ``gtol`` and ``max_nfev``, and
    refuses bounds and anything else that scipy would do.

    ``settings['method'] = 'auto'``, the default of these optimizers, makes
    the choice for each fit: the device solver when the fit has at least
    :attr:`auto_threshold` pixels and nothing that the device solver
    refuses (bounds, another loss, another setting of scipy), and otherwise
    the solver of scipy, ``'lm'`` for least squares and ``'trf'`` for a
    robust loss or bounds.  :attr:`solver` says which one the last fit used.

    A subclass defines :attr:`ops` and the methods ``_to_device``,
    ``_hologram``, ``_full`` and ``_all_finite``, and may define
    ``_refine``.

    Inherits from :class:`~pylorenzmie.analysis.Optimizer.Optimizer`.
    '''

    devicedata: Any = None      # the pixels, on the device

    default_method: str = 'auto'

    auto_threshold: int = AUTO_THRESHOLD
    '''Fewest pixels for which the method ``'auto'`` fits on the device.'''

    solver: str | None = None
    '''The method of the last fit (``'device'``, ``'lm'``, ``'trf'``, ...);
    ``None`` before the first.'''

    @property
    def ops(self) -> ArrayOps:
        '''The operations of the library of the arrays of the device.'''
        raise NotImplementedError

    def _to_device(self, pixels: Image) -> Any:
        '''Copy the pixels to the device, in the precision of the model.'''
        raise NotImplementedError

    def _hologram(self) -> Any:
        '''The hologram of the model, left on the device.'''
        raise NotImplementedError

    def _full(self, shape: tuple[int, ...], value: float) -> Any:
        '''An array of the device of that shape, filled with the value.'''
        raise NotImplementedError

    def _all_finite(self, array: Any) -> bool:
        '''Whether every element of the array of the device is finite.'''
        raise NotImplementedError

    def _refine(self) -> Refine | None:
        '''Residuals and Jacobian in a higher precision than the model has,
        for the covariance of a fit; None if the model has no higher
        precision, or if it computes in the highest already.'''
        return None

    @property
    def data(self) -> Image | None:
        '''Pixels being fitted; setting them copies them to the device.'''
        return self._data

    @data.setter
    def data(self, data: Image | None) -> None:
        if data is None:
            self._data = self.devicedata = None
        else:
            self._load(data)

    def _load(self, pixels: Image) -> None:
        super()._load(pixels)
        self.devicedata = self._to_device(pixels)

    def _difference(self) -> Image:
        noise = self.model.instrument.noise
        residuals = (self._hologram() - self.devicedata) / noise
        return self.ops.to_host(residuals)

    def optimize(self, hologram: Hologram) -> pd.Series:
        if self.settings.get('method') == 'device':
            self._check_device()
        return super().optimize(hologram)

    def _check_device(self) -> None:
        '''Raise a ValueError for what the method 'device' does not do.'''
        settings = self.settings
        for name in settings:
            if name not in DEVICE_SETTINGS:
                raise ValueError(f"the method 'device' does not take the "
                                 f'setting {name!r}')
        if settings.get('loss', 'linear') not in ('linear', 'cauchy'):
            raise ValueError("the method 'device' does least squares or "
                             "the 'cauchy' loss, not "
                             f"{settings['loss']!r}")
        for name, usual in (('x_scale', 'jac'), ('jac', '2-point')):
            if settings.get(name, usual) != usual:
                raise ValueError(f"the method 'device' needs {name} = "
                                 f'{usual!r}, not {settings[name]!r}')
        if self._bounds:
            raise ValueError("the method 'device' does not take bounds: "
                             "use 'trf'")

    def _device_residuals(self, values: NDArray[np.floating]) -> Any:
        '''The residuals of the model at the values, left on the device.'''
        self.model.properties = dict(zip(self.variables, values, strict=True))
        try:
            residuals = ((self._hologram() - self.devicedata)
                         / self.model.instrument.noise)
        except ModelDomainError:
            if not self._started:
                raise
            return self._full(self.devicedata.shape, PENALTY)
        if not self._started and not self._all_finite(residuals):
            raise self._not_finite(values)
        self._started = True
        return residuals

    def _choose(self, settings: Settings) -> str:
        '''The method that ``'auto'`` stands for in this fit.'''
        if self._pixels.size >= self.auto_threshold:
            try:
                self._check_device()
            except ValueError:
                pass
            else:
                return 'device'
        robust = settings.get('loss', 'linear') != 'linear'
        return 'trf' if robust or 'bounds' in settings else 'lm'

    def _solve(self,
               p0: NDArray[np.floating],
               settings: Settings) -> OptimizeResult:
        if settings.get('method') == 'auto':
            settings['method'] = self._choose(settings)
        self.solver = settings.get('method')
        if settings.get('method') != 'device':
            return super()._solve(p0, settings)
        ops = self.ops
        loss = settings.get('loss', 'linear')
        f_scale = settings.get('f_scale', 1.)
        keywords: dict[str, Any] = dict(
            steps=self._steps(p0),
            ops=ops,
            ftol=settings.get('ftol', 1e-7),
            xtol=settings.get('xtol', 1e-8),
            gtol=settings.get('gtol', 1e-6),
            max_nfev=settings.get('max_nfev'),
            refine=self._refine())
        self._started = False
        x = p0
        scale = float(f_scale) if loss == 'cauchy' and f_scale != 'auto' \
            else None
        if loss == 'cauchy' and f_scale == 'auto':
            # least squares first, to match the scale to its residuals
            first = device_least_squares(self._device_residuals,
                                         p0,
                                         **dict(keywords, refine=None))
            x = first.x
            scale = matched_scale(self._device_residuals(x),
                                  ops,
                                  MATCHED_SCALE,
                                  MINIMUM_SPREAD)
        fit = device_least_squares(self._device_residuals,
                                   x,
                                   scale=scale,
                                   **keywords)
        if loss == 'cauchy' and f_scale == 'auto':
            fit.unit_loss = 'cauchy'                # see _statistics
        return fit

    def _covariance(self, res: OptimizeResult) -> NDArray[np.floating]:
        if res.get('normal') is None:
            return super()._covariance(res)
        values, vectors = np.linalg.eigh(res.normal)
        threshold = (np.finfo(float).eps * self._pixels.size)**2 * values[-1]
        keep = values > threshold
        return (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
