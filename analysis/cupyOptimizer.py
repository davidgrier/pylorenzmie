'''Least-squares fitting with the residual on an NVIDIA GPU.

:class:`cupyOptimizer` is an :class:`~pylorenzmie.analysis.Optimizer.Optimizer`
for the :class:`~pylorenzmie.theory.cupyLorenzMie.cupyLorenzMie` calculator.
The hologram and the residual are computed on the GPU, and only the residual
vector is copied to the processor for the solver; with the method
``'device'``, the solver runs on the GPU too.  It needs the ``cupy``
package.
'''

from typing import Any
import cupy as cp

from pylorenzmie.analysis.devicelm import ArrayOps, NumpyOps
from pylorenzmie.analysis.DeviceOptimizer import DeviceOptimizer
from pylorenzmie.lib.lmtypes import Image

OPS = NumpyOps(cp)


class cupyOptimizer(DeviceOptimizer):
    '''GPU-accelerated optimizer using CuPy.

    Subclass of :class:`~pylorenzmie.analysis.DeviceOptimizer.DeviceOptimizer`
    that keeps hologram computation and residual evaluation on the GPU.  The
    pixels are copied to the GPU when a fit starts, and only the residual
    vector comes back to the CPU for the solver.

    Inherits from
    :class:`~pylorenzmie.analysis.DeviceOptimizer.DeviceOptimizer`.

    The solver is that of scipy, by default: only the residual is computed
    on the GPU, and each residual vector is copied to the processor.  With
    ``settings['method'] = 'device'`` the whole fit runs on the GPU, with
    :func:`~pylorenzmie.analysis.devicelm.device_least_squares`, and only
    the normal equations of a few parameters come back.  On a TITAN RTX that
    is 2 to 5 times faster for least squares (3.5 to 7.7 times for a robust
    loss) for an image of 40,000 pixels or more, and no faster for one of
    10,000 pixels or fewer.  The solver does least squares or a
    Cauchy loss (``loss='cauchy'``, with ``f_scale`` a number or
    ``'auto'``) with ``ftol``, ``xtol``, ``gtol`` and ``max_nfev``, and
    refuses bounds and anything else that scipy would do.  The
    uncertainties come from a Jacobian by central differences at the
    solution, which is good to 0.4% in single precision.

    Parameters
    ----------
    double_precision : bool, optional
        Whether the model computes in double precision, which takes about
        ten times longer on a consumer GPU.  Default: ``None``, which leaves
        the model as it is.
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
                 double_precision: bool | None = None,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if double_precision is not None:
            self.model.double_precision = double_precision

    @property
    def ops(self) -> ArrayOps:
        return OPS

    def _to_device(self, pixels: Image) -> cp.ndarray:
        return cp.asarray(pixels, dtype=self.model.dtype)

    def _hologram(self) -> cp.ndarray:
        return self.model.hologram(device=True)

    def _full(self, shape: tuple[int, ...], value: float) -> cp.ndarray:
        return cp.full(shape, value, dtype=self.model.dtype)

    def _all_finite(self, array: cp.ndarray) -> bool:
        return bool(cp.isfinite(array).all())


if __name__ == '__main__':  # pragma: no cover
    print('SINGLE PRECISION')
    cupyOptimizer.example()
    print('\nDOUBLE PRECISION')
    cupyOptimizer.example(double_precision=True)
