'''Levenberg-Marquardt for a model that is computed on a device.

A fit of a hologram has a handful of parameters and thousands to millions of
pixels.  scipy copies the residual of every pixel to the processor, forms the
Jacobian there, and solves the same few equations at each step.
:func:`device_least_squares` keeps everything that has a size of the number
of pixels (the residuals, their differences, the products with the Jacobian)
on the device, and moves only the normal equations, a matrix of the size of
the number of parameters, to the processor.

The arrays belong to a library that follows the interface of NumPy, given as
``xp`` (``cupy``, for example), with ``to_host`` to copy an array to a NumPy
array.  With NumPy itself the algorithm runs on the processor, which is how
the tests check it against scipy.

The step is that of Levenberg-Marquardt with the damping of Nielsen and the
scaling of Marquardt (the diagonal of the normal matrix), which is what
``x_scale='jac'`` does for scipy.  The Jacobian is formed by forward
differences, with steps that the caller chooses to suit the precision of the
model.  A loss other than least squares is the Cauchy loss, solved by
weighting each pixel by the derivative of the loss, as in iteratively
reweighted least squares.

The covariance comes from the normal matrix of the Jacobian at the solution,
which the caller can recompute in a higher precision (``refine``).  For a
robust loss it is formed with the weights of the modified Jacobian of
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
Refine = Callable[[Vector], tuple[Array, Array]]

_MESSAGES = {
    -1: 'The residuals or the Jacobian are not finite.',
    0: 'The number of evaluations reached max_nfev.',
    1: 'The relative fall of the cost is below ftol.',
    2: 'The step is below xtol, or too small to change the cost.',
    3: 'The gradient is orthogonal to the residuals to within gtol.',
}

_EPS = np.finfo(float).eps
_MAX_DAMPING = 1e16


def matched_scale(residuals: Array,
                  xp: ModuleType,
                  factor: float,
                  smallest: float) -> float:
    '''Scale of a robust loss that matches a set of residuals.

    Parameters
    ----------
    residuals : array
        Residuals of a least-squares fit, in units of the noise.
    xp : module
        Library of the array.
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
    spread = 1.4826 * float(xp.median(xp.abs(residuals)))
    return factor * max(spread, smallest)


def _cost(residuals: Array, xp: ModuleType, scale: float | None) -> float:
    '''Half the sum of the loss of each residual, in double precision.'''
    r = residuals.astype(xp.float64)
    if scale is None:
        return 0.5 * float(xp.sum(r * r))
    return 0.5 * scale**2 * float(xp.sum(xp.log1p((r / scale)**2)))


def _weights(residuals: Array,
             xp: ModuleType,
             scale: float | None) -> Array | None:
    '''Derivative of the Cauchy loss of each residual, or None.'''
    if scale is None:
        return None
    return 1. / (1. + (residuals.astype(xp.float64) / scale)**2)


def _covariance_weights(residuals: Array,
                        xp: ModuleType,
                        scale: float | None) -> Array | None:
    '''Weights of the modified Jacobian of scipy for the Cauchy loss.

    ``rho' + 2 rho'' r**2``, at least the machine epsilon, which makes the
    normal matrix the Gauss-Newton matrix of scipy's robust fit.
    '''
    if scale is None:
        return None
    z = (residuals.astype(xp.float64) / scale)**2
    return xp.maximum((1. - z) / (1. + z)**2, _EPS)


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
                 xp: ModuleType,
                 to_host: Callable[[Array], Vector],
                 max_nfev: int) -> None:
        self.fun = fun
        self.steps = steps
        self.xp = xp
        self.to_host = to_host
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
        return self.xp.stack(columns, axis=1).astype(self.xp.float64)

    def run(self,
            x0: Vector,
            scale: float | None,
            ftol: float,
            xtol: float,
            gtol: float) -> tuple[Vector, Array, float, int]:
        '''Minimize from x0; returns x, residuals, cost and the status.'''
        xp, to_host = self.xp, self.to_host
        x = np.array(x0, dtype=float)
        r = self.residuals(x)
        F = _cost(r, xp, scale)
        mu = 1e-3
        nu = 2.
        status = 0
        while self.nfev < self.max_nfev:
            J = self.jacobian(x, r)
            w = _weights(r, xp, scale)
            rr = r.astype(xp.float64)
            A = to_host(_normal(J, w))
            g = to_host(J.T @ (rr if w is None else w * rr))
            weighted = rr if w is None else xp.sqrt(w) * rr
            norm = float(xp.sqrt(xp.sum(weighted * weighted)))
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
                F_new = _cost(r_new, xp, scale)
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
                         xp: ModuleType,
                         to_host: Callable[[Array], Vector],
                         scale: float | None = None,
                         ftol: float = 1e-7,
                         xtol: float = 1e-8,
                         gtol: float = 1e-6,
                         max_nfev: int | None = None,
                         refine: Refine | None = None) -> OptimizeResult:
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
    xp : module
        Library of the arrays (``numpy``, ``cupy``).
    to_host : callable
        Copies an array of the device to a NumPy array.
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
    refine : callable, optional
        ``refine(x)`` returns the residuals and the Jacobian (an array of
        shape ``(npixels, nparameters)``) at ``x``, in a higher precision
        than ``fun`` has, for the covariance.  Default: those of ``fun``
        and of the forward differences.

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        ``x`` (the parameters), ``fun`` (the residuals, a NumPy array),
        ``cost`` (the half sum of the loss), ``normal`` (the matrix
        ``J^T W J`` of the covariance, with the weights of scipy's modified
        Jacobian), ``success``, ``status`` (-1: not finite; 0: ``max_nfev``;
        1: ``ftol``; 2: ``xtol``; 3: ``gtol``), ``message``, ``nfev`` and
        ``njev``.
        ``jac`` is ``None``: the Jacobian stays on the device.

    Notes
    -----
    The sums are in double precision, which a device must have (a model of
    Apple's Metal cannot meet that).
    '''
    x0 = np.array(x0, dtype=float)
    nfev = 2000 if max_nfev is None else max_nfev
    fit = _Fit(fun, np.asarray(steps, dtype=float), xp, to_host, nfev)
    x, r, F, status = fit.run(x0, scale, ftol, xtol, gtol)
    if refine is None:
        J = fit.jacobian(x, r)
    else:
        r, J = refine(x)
        F = _cost(r, xp, scale)
    normal = to_host(_normal(J, _covariance_weights(r, xp, scale)))
    return OptimizeResult(x=x,
                          fun=to_host(r).astype(float),
                          cost=F,
                          jac=None,
                          normal=normal,
                          success=status > 0,
                          status=status,
                          message=_MESSAGES[status],
                          nfev=fit.nfev,
                          njev=fit.njev)
