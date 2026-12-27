'''Least-squares fitting with the whole fit on a GPU, with PyTorch.

:class:`torchOptimizer` is a
:class:`~pylorenzmie.analysis.DeviceOptimizer.DeviceOptimizer` for the
:class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie` calculator, which
computes in single precision on CUDA, Intel (XPU) and Apple (MPS) GPUs.  The
hologram and the residual are computed on the GPU, and with the method
``'device'`` the solver runs there too.  It needs the ``torch`` package, which
takes a few seconds to import: ``pylorenzmie.analysis`` does not import this
module, so use ``from pylorenzmie.analysis.torchOptimizer import
torchOptimizer``.
'''

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray
import torch

from pylorenzmie.analysis.devicelm import ArrayOps
from pylorenzmie.analysis.DeviceOptimizer import DeviceOptimizer
from pylorenzmie.lib.lmtypes import Image


class TorchOps(ArrayOps):
    '''The operations of PyTorch for the solver.

    Parameters
    ----------
    dtype : torch.dtype, optional
        Precision of the sums and of the normal matrix.  Default:
        ``torch.float64``.  Apple GPUs have no double precision, and some
        Intel ones have none either: use ``torch.float32`` for them.
    '''

    def __init__(self, dtype: torch.dtype = torch.float64) -> None:
        self.dtype = dtype

    def wide(self, a: Any) -> torch.Tensor:
        return a.to(self.dtype)

    def stack(self, columns: list[Any]) -> torch.Tensor:
        return torch.stack(columns, dim=1)

    def sum(self, a: Any) -> float:
        return float(a.sum())

    def log1p(self, a: Any) -> torch.Tensor:
        return torch.log1p(a)

    def sqrt(self, a: Any) -> torch.Tensor:
        return torch.sqrt(a)

    def abs(self, a: Any) -> torch.Tensor:
        return torch.abs(a)

    def maximum(self, a: Any, smallest: float) -> torch.Tensor:
        return a.clamp(min=smallest)

    def median(self, a: Any) -> float:
        return float(a.median())

    def to_host(self, a: Any) -> NDArray[np.floating]:
        return np.array(a.detach().cpu().double().numpy(), dtype=float)


class torchOptimizer(DeviceOptimizer):
    '''GPU-accelerated optimizer using PyTorch.

    Subclass of :class:`~pylorenzmie.analysis.DeviceOptimizer.DeviceOptimizer`
    that keeps hologram computation and residual evaluation on the GPU.  The
    pixels are copied to the GPU when a fit starts.  By default
    (``settings['method'] = 'auto'``) a fit of at least
    ``auto_threshold`` pixels runs on the GPU as a whole, as it always
    does with ``'device'``; for a smaller one the residual vector comes back
    to the CPU for the solver of scipy.

    The model is single precision, so the uncertainties of a fit with the
    method ``'device'`` come from a Jacobian in single precision, which
    :class:`~pylorenzmie.theory.torchLorenzMie.torchLorenzMie` differences
    with the steps of its ``diff_steps``.

    Inherits from
    :class:`~pylorenzmie.analysis.DeviceOptimizer.DeviceOptimizer`.

    Parameters
    ----------
    sum_dtype : torch.dtype, optional
        Precision of the sums of the solver.  Default: ``torch.float64`` on
        CUDA, and ``torch.float32`` on the Apple and Intel GPUs, which may
        have no double precision.
    *args, **kwargs
        Passed to :class:`~pylorenzmie.analysis.Optimizer.Optimizer`.

    Notes
    -----
    The ``method`` attribute is ``'torch'``, which is a substring of
    ``torchLorenzMie.method = 'torch numpy'``, satisfying the optimizer
    compatibility check.
    '''

    method: str = 'torch'

    def __init__(self,
                 *args: Any,
                 sum_dtype: Optional[torch.dtype] = None,
                 **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if sum_dtype is None:
            cuda = self.model.device.type == 'cuda'
            sum_dtype = torch.float64 if cuda else torch.float32
        self._ops = TorchOps(sum_dtype)

    @property
    def ops(self) -> ArrayOps:
        return self._ops

    def _to_device(self, pixels: Image) -> torch.Tensor:
        return torch.as_tensor(np.asarray(pixels),
                               dtype=torch.float32,
                               device=self.model.device)

    def _hologram(self) -> torch.Tensor:
        return self.model.hologram(device=True)

    def _full(self, shape: tuple[int, ...], value: float) -> torch.Tensor:
        return torch.full(shape,
                          value,
                          dtype=torch.float32,
                          device=self.model.device)

    def _all_finite(self, array: torch.Tensor) -> bool:
        return bool(torch.isfinite(array).all())


if __name__ == '__main__':  # pragma: no cover
    torchOptimizer.example()
