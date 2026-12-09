'''Levenberg-Marquardt for a model that is computed on a device.

A fit of a hologram has a handful of parameters and thousands to millions of
pixels.  scipy copies the residual of every pixel to the processor, forms the
Jacobian there, and solves the same few equations at each step.
:func:`device_least_squares` keeps everything that has a size of the number
of pixels (the residuals, their differences, the products with the Jacobian)
on the device, and moves only the normal equations, a matrix of the size of
the number of parameters, to the processor.

The arrays belong to a library, which an object of the class :class:`ArrayOps`
gives the few operations that the solver needs: :class:`NumpyOps` for NumPy
and the libraries that follow its interface (CuPy), and the one of
:mod:`~pylorenzmie.analysis.torchOptimizer` for PyTorch.  With NumPy itself the
algorithm runs on the processor, which is how the tests check it against scipy.

The step is that of Levenberg-Marquardt with the damping of Nielsen and the
scaling of Marquardt (the diagonal of the normal matrix), which is what
``x_scale='jac'`` does for scipy.  The Jacobian is formed by forward
differences, with steps that the caller chooses to suit the precision of the
model.  A loss other than least squares is the Cauchy loss, solved by
weighting each pixel by the derivative of the loss, as in iteratively
reweighted least squares.

The covariance comes from the normal matrix of the Jacobian at the solution,
which is formed by central differences: in single precision they are good to
0.4% in the uncertainties of a sphere of up to 3 um, where forward
differences are off by 5%, and they cost 2 n evaluations for n parameters.
For a robust loss it is formed with the weights of the modified Jacobian of
:func:`scipy.optimize.least_squares`, so that the uncertainties are those of
:class:`~pylorenzmie.analysis.Optimizer.Optimizer`.

:class:`~pylorenzmie.analysis.cupyOptimizer.cupyOptimizer` uses it when the
``method`` of its settings is ``'device'``.

References
----------
1. K. Madsen, H. B. Nielsen and O. Tingleff, "Methods for non-linear least
   squares problems," Technical University of Denmark (2004).
2. H. B. Nielsen, "Damping parameter in Marquardt's method," Technical Report
   IMM-REP-1999-05, Technical University of Denmark (1999).
'''

from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult

Vector = NDArray[np.floating]
Matrix = NDArray[np.floating]
Array = Any         # an array of the library that computes on the device

_MESSAGES = {
    -1: 'The residuals or the Jacobian are not finite.',
    0: 'The number of evaluations reached max_nfev.',
    1: 'The relative fall of the cost is below ftol.',
    2: 'The step is below xtol, or too small to change the cost.',
    3: 'The gradient is orthogonal to the residuals to within gtol.',
}

_EPS = np.finfo(float).eps
_MAX_DAMPING = 1e16


class ArrayOps:
    '''The operations of an array library that the solver needs.

    A subclass gives them for a library (see :class:`NumpyOps`).  The arrays
    must also support ``*``, ``@``, ``.T``, ``[:, None]`` and ``float()``
    of a one-element result, as NumPy, CuPy and PyTorch do.
    '''

    def wide(self, a: Array) -> Array:
        '''The array in the precision of the sums and the normal matrix.'''
        raise NotImplementedError

    def stack(self, columns: list[Array]) -> Array:
        '''The columns side by side, an array of shape (npixels, ncolumns).'''
        raise NotImplementedError

    def sum(self, a: Array) -> float:
        '''The sum of the elements.'''
        raise NotImplementedError

    def log1p(self, a: Array) -> Array:
        '''The logarithm of one plus each element.'''
        raise NotImplementedError

    def sqrt(self, a: Array) -> Array:
        '''The square root of each element.'''
        raise NotImplementedError

    def abs(self, a: Array) -> Array:
        '''The magnitude of each element.'''
        raise NotImplementedError

    def maximum(self, a: Array, smallest: float) -> Array:
        '''Each element, but at least ``smallest``.'''
        raise NotImplementedError

    def median(self, a: Array) -> float:
        '''The median of the elements.'''
        raise NotImplementedError

    def to_host(self, a: Array) -> NDArray[np.floating]:
        '''A NumPy array of double precision with the elements.'''
        raise NotImplementedError


class NumpyOps(ArrayOps):
    '''The operations for a library with the interface of NumPy.

    Parameters
    ----------
    xp : module, optional
        The library: ``numpy`` (default) or ``cupy``.
    '''

    def __init__(self, xp: ModuleType = np) -> None:
        self.xp = xp
        asnumpy = getattr(xp, 'asnumpy', None)
        self._to_host = np.asarray if asnumpy is None else asnumpy

    def wide(self, a: Array) -> Array:
        return a.astype(self.xp.float64)

    def stack(self, columns: list[Array]) -> Array:
        return self.xp.stack(columns, axis=1)

    def sum(self, a: Array) -> float:
        return float(self.xp.sum(a))

    def log1p(self, a: Array) -> Array:
        return self.xp.log1p(a)

    def sqrt(self, a: Array) -> Array:
        return self.xp.sqrt(a)

    def abs(self, a: Array) -> Array:
        return self.xp.abs(a)

    def maximum(self, a: Array, smallest: float) -> Array:
        return self.xp.maximum(a, smallest)

    def median(self, a: Array) -> float:
        return float(self.xp.median(a))

    def to_host(self, a: Array) -> NDArray[np.floating]:
        return np.array(self._to_host(a), dtype=float)


def matched_scale(residuals: Array,
                  ops: ArrayOps,
                  factor: float,
                  smallest: float) -> float:
    '''Scale of a robust loss that matches a set of residuals.

    Parameters
    ----------
    residuals : array
        Residuals of a least-squares fit, in units of the noise.
    ops : ArrayOps
        Operations of the library of the array.
    factor : float
        Multiple of the spread of the residuals.
    smallest : float
        Smallest spread that is taken: data without noise would otherwise
        give a scale of zero.

    Returns
    -------
    scale : float
        ``factor`` times the spread, estimated from the median of the
        magnitudes of the residuals (1.4826 times it, as for Gaussian
        noise).
    '''
    spread = 1.4826 * ops.median(ops.abs(residuals))
    return factor * max(spread, smallest)


def _cost(residuals: Array, ops: ArrayOps, scale: float | None) -> float:
    '''Half the sum of the loss of each residual.'''
    r = ops.wide(residuals)
    if scale is None:
        return 0.5 * ops.sum(r * r)
    return 0.5 * scale**2 * ops.sum(ops.log1p((r / scale)**2))


def _weights(residuals: Array,
             ops: ArrayOps,
             scale: float | None) -> Array | None:
    '''Derivative of the Cauchy loss of each residual, or None.'''
    if scale is None:
        return None
    return 1. / (1. + (ops.wide(residuals) / scale)**2)


def _covariance_weights(residuals: Array,
                        ops: ArrayOps,
                        scale: float | None) -> Array | None:
    '''Weights of the modified Jacobian of scipy for the Cauchy loss.

    ``rho' + 2 rho'' r**2``, at least the machine epsilon, which makes the
    normal matrix the Gauss-Newton matrix of scipy's robust fit.
    '''
    if scale is None:
        return None
    z = (ops.wide(residuals) / scale)**2
    return ops.maximum((1. - z) / (1. + z)**2, _EPS)


def _normal(jacobian: Array, weights: Array | None) -> Array:
    '''J^T W J, with W the diagonal matrix of the weights.'''
    if weights is None:
        return jacobian.T @ jacobian
    return jacobian.T @ (jacobian * weights[:, None])


class _Fit:
    '''State of one run of the damped Gauss-Newton iteration.'''

    def __init__(self,
                 fun: Callable[[Vector], Array],
                 steps: Vector,
                 ops: ArrayOps,
                 max_nfev: int) -> None:
        self.fun = fun
        self.steps = steps
        self.ops = ops
        self.max_nfev = max_nfev
        self.nfev = 0
        self.njev = 0

    def residuals(self, x: Vector) -> Array:
        self.nfev += 1
        return self.fun(x)

    def jacobian(self, x: Vector, residuals: Array) -> Array:
        '''Forward differences of the residuals, in double precision.'''
        columns = []
        for index, step in enumerate(self.steps):
            moved = np.array(x, dtype=float)
            moved[index] += step
            columns.append((self.residuals(moved) - residuals) / step)
        self.njev += 1
        return self.ops.wide(self.ops.stack(columns))

    def central(self, x: Vector) -> Array:
        '''Central differences of the residuals, in double precision.'''
        columns = []
        for index, step in enumerate(self.steps):
            up = np.array(x, dtype=float)
            down = np.array(x, dtype=float)
            up[index] += step
            down[index] -= step
            columns.append((self.residuals(up) - self.residuals(down))
                           / (2. * step))
        self.njev += 1
        return self.ops.wide(self.ops.stack(columns))

    def run(self,
            x0: Vector,
            scale: float | None,
            ftol: float,
            xtol: float,
            gtol: float) -> tuple[Vector, Array, float, int]:
        '''Minimize from x0; returns x, residuals, cost and the status.'''
        ops = self.ops
        x = np.array(x0, dtype=float)
        r = self.residuals(x)
        F = _cost(r, ops, scale)
        mu = 1e-3
        nu = 2.
        status = 0
        while self.nfev < self.max_nfev:
            J = self.jacobian(x, r)
            w = _weights(r, ops, scale)
            rr = ops.wide(r)
            A = ops.to_host(_normal(J, w))
            g = ops.to_host(J.T @ (rr if w is None else w * rr))
            weighted = rr if w is None else ops.sqrt(w) * rr
            norm = float(np.sqrt(ops.sum(weighted * weighted)))
            diagonal = np.diag(A).copy()
            diagonal[diagonal <= 0.] = 1.
            if not (np.isfinite(A).all() and np.isfinite(g).all()):
                return x, r, F, -1
            if norm == 0. or np.max(np.abs(g) / (np.sqrt(diagonal)
                                                 * norm)) <= gtol:
                return x, r, F, 3
            accepted = False
            trial, r_new, F_new, gain = x, r, F, 0.
            while self.nfev < self.max_nfev:
                # the matrix is positive definite, as mu and diagonal are
                step = -np.linalg.solve(A + mu * np.diag(diagonal), g)
                if (np.linalg.norm(step)
                        <= xtol * (np.linalg.norm(x) + xtol)):
                    return x, r, F, 2
                predicted = 0.5 * step @ (mu * diagonal * step - g)
                trial = x + step
                r_new = self.residuals(trial)
                F_new = _cost(r_new, ops, scale)
                if np.isfinite(F_new) and predicted > 0.:
                    gain = (F - F_new) / predicted
                    if gain > 0.:
                        accepted = True
                        break
                    # A step that was predicted to gain less than ftol and
                    # did not: the model cannot resolve more (a model in
                    # single precision does this).
                    if predicted <= ftol * F:
                        return x, r, F, 1
                mu *= nu
                nu *= 2.
                if mu > _MAX_DAMPING:       # the steps are negligible
                    return x, r, F, 2
            if not accepted:
                break
            fall = F - F_new
            x, r, F = trial, r_new, F_new
            mu *= max(1. / 3., 1. - (2. * gain - 1.)**3)
            nu = 2.
            if fall <= ftol * F:
                return x, r, F, 1
        return x, r, F, status


def device_least_squares(fun: Callable[[Vector], Array],
                         x0: Vector,
                         steps: Vector,
                         ops: ArrayOps,
                         scale: float | None = None,
                         ftol: float = 1e-7,
                         xtol: float = 1e-8,
                         gtol: float = 1e-6,
                         max_nfev: int | None = None,
                         covariance: bool = True) -> OptimizeResult:
    '''Least squares, or a Cauchy loss, of residuals on a device.

    Parameters
    ----------
    fun : callable
        ``fun(x)`` returns the residuals at the parameters ``x`` (a NumPy
        array) as an array of the device, in units of the noise.  It may
        be in single precision.
    x0 : numpy.ndarray
        Starting values.
    steps : numpy.ndarray
        Steps of the forward differences of the Jacobian, in the units of
        the parameters.  A model in single precision needs steps that
        its precision resolves.
    ops : ArrayOps
        The operations of the library of the arrays (:class:`NumpyOps` for
        NumPy and CuPy).
    scale : float, optional
        ``None`` (default) for least squares, otherwise the scale ``C`` of
        the Cauchy loss ``C**2 log(1 + (r / C)**2) / 2``, in units of the
        noise.
    ftol : float, optional
        The fit stops when a step lowers the cost by less than this fraction
        of it.  Default: 1e-7.
    xtol : float, optional
        The fit stops when a step is shorter than this fraction of the
        length of the parameters.  Default: 1e-8.
    gtol : float, optional
        The fit stops when the largest cosine between the residuals and a
        column of the Jacobian is below this.  Default: 1e-6.
    max_nfev : int, optional
        Number of evaluations of ``fun``, those of the Jacobian included.
        No iteration starts, and no trial step, after it is spent, but the
        Jacobian of an iteration that is under way and the one of the
        covariance are completed.  Default: 2000.
    covariance : bool, optional
        If False, leave out the Jacobian at the solution, and ``normal`` is
        None.  Default: True.

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        ``x`` (the parameters), ``fun`` (the residuals, a NumPy array),
        ``cost`` (the half sum of the loss), ``normal`` (the matrix
        ``J^T W J`` of the covariance, with the weights of scipy's modified
        Jacobian; None without ``covariance``), ``success``, ``status``
        (-1: not finite; 0: ``max_nfev``; 1: ``ftol``; 2: ``xtol``;
        3: ``gtol``), ``message``, ``nfev`` and ``njev``.
        ``jac`` is ``None``: the Jacobian stays on the device.

    Notes
    -----
    The sums are in double precision, which a device must have (a model of
    Apple's Metal cannot meet that).
    '''
    x0 = np.array(x0, dtype=float)
    nfev = 2000 if max_nfev is None else max_nfev
    fit = _Fit(fun, np.asarray(steps, dtype=float), ops, nfev)
    x, r, F, status = fit.run(x0, scale, ftol, xtol, gtol)
    normal = None
    if covariance:
        J = fit.central(x)
        normal = ops.to_host(_normal(J, _covariance_weights(r, ops, scale)))
    return OptimizeResult(x=x,
                          fun=ops.to_host(r),
                          cost=F,
                          jac=None,
                          normal=normal,
                          success=status > 0,
                          status=status,
                          message=_MESSAGES[status],
                          nfev=fit.nfev,
                          njev=fit.njev)
