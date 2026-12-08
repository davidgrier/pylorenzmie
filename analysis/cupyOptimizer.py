'''Least-squares fitting with the residual on an NVIDIA GPU.

:class:`cupyOptimizer` is an :class:`~pylorenzmie.analysis.Optimizer.Optimizer`
for the :class:`~pylorenzmie.theory.cupyLorenzMie.cupyLorenzMie` calculator.
The hologram and the residual are computed on the GPU, and only the residual
vector is copied to the processor for the solver; with the method
``'device'``, the solver runs on the GPU too.  It needs the ``cupy``
package.
'''

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
import cupy as cp
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.optimize import OptimizeResult

from pylorenzmie.analysis import Optimizer
from pylorenzmie.analysis.devicelm import device_least_squares, matched_scale
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.analysis.Optimizer import (MATCHED_SCALE, MINIMUM_SPREAD,
                                            PENALTY)
from pylorenzmie.lib.lmtypes import Image, Settings
from pylorenzmie.theory.Sphere import ModelDomainError

DEVICE_SETTINGS = ('method', 'loss', 'f_scale', 'ftol', 'xtol', 'gtol',
                   'max_nfev', 'diff_step', 'x_scale', 'jac')
'''The settings that the method ``'device'`` takes.'''


class cupyOptimizer(Optimizer):
    '''GPU-accelerated optimizer using CuPy.

    Subclass of :class:`~pylorenzmie.analysis.Optimizer.Optimizer` that keeps
    hologram computation and residual evaluation on the GPU.  The pixels are
    copied to the GPU when a fit starts, and only the residual vector comes
    back to the CPU for the solver.

    Inherits from :class:`~pylorenzmie.analysis.Optimizer`.

    The solver is that of scipy, by default: only the residual is computed
    on the GPU, and each residual vector is copied to the processor.  With
    ``settings['method'] = 'device'`` the whole fit runs on the GPU, with
    :func:`~pylorenzmie.analysis.devicelm.device_least_squares`, and only
    the normal equations of a few parameters come back.  On a TITAN RTX that
    is 2 to 3 times faster for least squares (3 to 6 times for a robust
    loss) for an image of 40,000 pixels or more, and no faster for one of
    10,000 pixels or fewer.  The solver does least squares or a
    Cauchy loss (``loss='cauchy'``, with ``f_scale`` a number or
    ``'auto'``) with ``ftol``, ``xtol``, ``gtol`` and ``max_nfev``, and
    refuses bounds and anything else that scipy would do.  A fit in single
    precision has its uncertainties from a Jacobian that is computed again
    in double precision.

    Parameters
    ----------
    double_precision : bool, optional
        If True, use double-precision arithmetic on the GPU.
        Default: False (single precision, about ten times faster on a
        consumer GPU).
    *args, **kwargs
        Passed to :class:`~pylorenzmie.analysis.Optimizer.Optimizer`.

    Notes
    -----
    The ``method`` attribute is ``'cupy'``, which is a substring of
    ``cupyLorenzMie.method = 'cupy numpy'``, satisfying the optimizer
    compatibility check.
    '''

    method: str = 'cupy'

    def __init__(self, *args: Any,
                 double_precision: bool = False,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model.double_precision = double_precision

    @property
    def data(self) -> Image | None:
        '''Pixels being fitted; setting them copies them to the GPU.'''
        return self._data

    @data.setter
    def data(self, data: Image | None) -> None:
        if data is None:
            self._data = self.devicedata = None
        else:
            self._load(data)

    def _load(self, pixels: Image) -> None:
        super()._load(pixels)
        self.devicedata = cp.asarray(pixels, dtype=self.model.dtype)

    def _difference(self) -> Image:
        noise = self.model.instrument.noise
        hologram = self.model.hologram(device=True)
        return ((hologram - self.devicedata) / noise).get()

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

    def _device_residuals(self,
                          values: NDArray[np.floating]) -> cp.ndarray:
        '''The residuals of the model at the values, left on the GPU.'''
        self.model.properties = dict(zip(self.variables, values, strict=True))
        try:
            hologram = self.model.hologram(device=True)
            residuals = ((hologram - self.devicedata)
                         / self.model.instrument.noise)
        except ModelDomainError:
            if not self._started:
                raise
            return cp.full(self.devicedata.shape,
                           PENALTY,
                           dtype=self.model.dtype)
        if not self._started and not bool(cp.isfinite(residuals).all()):
            raise self._not_finite(values)
        self._started = True
        return residuals

    @contextmanager
    def _double_precision(self) -> Iterator[None]:
        '''The model in double precision, for the covariance.'''
        model = self.model
        if model.double_precision:
            yield
            return
        model.double_precision = True
        try:
            yield
        finally:
            model.double_precision = False

    def _exact(self,
               values: NDArray[np.floating]) -> tuple[cp.ndarray,
                                                      cp.ndarray]:
        '''Residuals and Jacobian at the values in double precision.'''
        data = cp.asarray(self._pixels, dtype=cp.float64)
        noise = self.model.instrument.noise
        with self._double_precision():
            def residuals(values: NDArray[np.floating]) -> cp.ndarray:
                names = self.variables
                self.model.properties = dict(zip(names, values, strict=True))
                return (self.model.hologram(device=True) - data) / noise

            r = residuals(values)
            columns = []
            for index, step in enumerate(self._steps(values)):
                moved = np.array(values, dtype=float)
                moved[index] += step
                columns.append((residuals(moved) - r) / step)
        return r, cp.stack(columns, axis=1)

    def _solve(self,
               p0: NDArray[np.floating],
               settings: Settings) -> OptimizeResult:
        if settings.get('method') != 'device':
            return super()._solve(p0, settings)
        loss = settings.get('loss', 'linear')
        f_scale = settings.get('f_scale', 1.)
        keywords: dict[str, Any] = dict(
            steps=self._steps(p0),
            xp=cp,
            to_host=cp.asnumpy,
            ftol=settings.get('ftol', 1e-7),
            xtol=settings.get('xtol', 1e-8),
            gtol=settings.get('gtol', 1e-6),
            max_nfev=settings.get('max_nfev'),
            refine=None if self.model.double_precision else self._exact)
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
                                  cp,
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


if __name__ == '__main__':  # pragma: no cover
    print('SINGLE PRECISION')
    cupyOptimizer.example()
    print('\nDOUBLE PRECISION')
    cupyOptimizer.example(double_precision=True)
