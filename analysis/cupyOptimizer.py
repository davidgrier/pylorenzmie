'''Least-squares fitting with the residual on an NVIDIA GPU.

:class:`cupyOptimizer` is an :class:`~pylorenzmie.analysis.Optimizer.Optimizer`
for the :class:`~pylorenzmie.theory.cupyLorenzMie.cupyLorenzMie` calculator.
The hologram and the residual are computed on the GPU.  With the method
``'device'`` the solver runs there too; with a method of scipy the residual
vector is copied to the processor for the solver.  The default, ``'auto'``,
chooses by the number of pixels.  It needs the ``cupy`` package.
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
    pixels are copied to the GPU when a fit starts.

    Inherits from
    :class:`~pylorenzmie.analysis.DeviceOptimizer.DeviceOptimizer`.

    By default (``settings['method'] = 'auto'``) a fit of at least
    ``auto_threshold`` pixels runs on the GPU as a whole, and a smaller
    one uses the solver of scipy, which gets each residual vector from the
    GPU.  With ``settings['method'] = 'device'`` the whole fit always runs on
    the GPU, with
    :func:`~pylorenzmie.analysis.devicelm.device_least_squares`, and only
    the normal equations of a few parameters come back.  That is faster for
    an image of 40,000 pixels or more, and not for one of 10,000 pixels or
    fewer.  The solver does least squares or a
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
