'''The form factor of a capsule and its derivatives, compiled.

:mod:`~pylorenzmie.analysis.FastCapsuleEstimator` spends most of its time
here.  One pass over the wavevectors gives the transform of the capsule and
its derivatives by the radius, the length and the angles.  The kernel runs on
one thread and releases the interpreter, so that several cells can be fitted
at once in threads.  Import it only if Numba is installed.
'''

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.special import jv

_PER_UNIT = 32                  # nodes of the tables in a unit of x
_LAST = 64.                     # the end of the tables


def _tables() -> NDArray[np.floating]:
    '''Values and slopes of the three functions of a slice, at the nodes.

    They are ``J_1(x) / x``, ``(sin x - x cos x) / x^3`` and
    ``J_2(x) / x^2``, whose slopes are ``-x`` times the next function of the
    same family: ``J_2(x) / x^2``, ``j_2(x) / x^2`` and ``J_3(x) / x^3``.
    '''
    x = np.arange(int(_LAST * _PER_UNIT) + 2) / _PER_UNIT
    y = np.where(x < 0.05, 1., x)
    sine, cosine = np.sin(y), np.cos(y)

    def series(near: NDArray, far: NDArray) -> NDArray:
        return np.where(x < 0.05, near, far)

    s = x**2
    third = series(1./8. - s/96. + s**2/3072., jv(2, y) / y**2)
    return np.stack([
        series(1./2. - s/16. + s**2/384., jv(1, y) / y),
        -x * third,
        series(1./3. - s/30. + s**2/840., (sine - y*cosine) / y**3),
        -x * series(1./15. - s/210. + s**2/7560.,
                    ((3. - y**2) * sine - 3.*y*cosine) / y**5),
        third,
        -x * series(1./48. - s/768. + s**2/30720., jv(3, y) / y**3)],
        axis=1)


TABLES = _tables()


@njit(cache=True, nogil=True, error_model='numpy', inline='always')
def _slice(tables, q, r, c):
    '''Transform across a slice, and its derivatives by q, r and c.

    Real and imaginary parts take turns.  See ``_disk`` of
    ``FastCapsuleEstimator``.
    '''
    x = min(q * r, _LAST)
    place = x * _PER_UNIT
    n = int(place)
    t = place - n
    h = 1. / _PER_UNIT
    # cubic Hermite interpolation, and its slope
    u = 1. - t
    a0, a1 = (1. + 2.*t) * u*u, t*t * (3. - 2.*t)
    b0, b1 = t * u*u * h, -t*t * u * h
    d1 = 6.*t*u * _PER_UNIT
    e0, e1 = u * (1. - 3.*t), t * (3.*t - 2.)
    f0 = tables[n]
    f1 = tables[n + 1]
    g1 = a0*f0[0] + a1*f1[0] + b0*f0[1] + b1*f1[1]
    g2 = a0*f0[2] + a1*f1[2] + b0*f0[3] + b1*f1[3]
    g3 = a0*f0[4] + a1*f1[4] + b0*f0[5] + b1*f1[5]
    s1 = d1*(f1[0] - f0[0]) + e0*f0[1] + e1*f1[1]
    s2 = d1*(f1[2] - f0[2]) + e0*f0[3] + e1*f1[3]
    s3 = d1*(f1[4] - f0[4]) + e0*f0[5] + e1*f1[5]
    w1, w2, w3 = 2.*np.pi*r*r, 8.*r*r*r, 4.*np.pi*r*r*r*r
    real, imag = w1*g1 - c*c*w3*g3, c*w2*g2
    slope_real, slope_imag = w1*s1 - c*c*w3*s3, c*w2*s2     # by x
    return (real, imag,
            slope_real * r, slope_imag * r,
            (2.*w1*g1 - 4.*c*c*w3*g3) / r + slope_real * q,
            3.*c*w2*g2 / r + slope_imag * q,
            -2.*c*w3*g3, w2*g2)


@njit(cache=True, nogil=True, error_model='numpy')
def capsule_form(q,
                 qsq,
                 a,
                 length,
                 c,
                 theta,
                 phi,
                 nodes,
                 weights,
                 tables,
                 slopes):
    '''Transform of a capsule, and its derivatives.

    Parameters
    ----------
    q : numpy.ndarray, shape (3, n)
        Wavevectors [rad/μm].
    qsq : numpy.ndarray, shape (n,)
        Their squares.
    a, length : float
        Radius and straight length [μm].
    c : float
        Delay of the light [rad/μm].
    theta, phi : float
        Orientation [rad].
    nodes, weights : numpy.ndarray
        Of the Gauss-Legendre rule on [-1, 1], for the caps.
    tables : numpy.ndarray
        :data:`TABLES`.
    slopes : bool
        Whether to compute the derivatives, which takes longer.

    Returns
    -------
    form : numpy.ndarray of complex, shape (6, n)
        The transform, and its derivatives by ``a``, ``length``, ``c``,
        ``theta`` and ``phi``.  Only the first row without ``slopes``.
    '''
    n = q.shape[1]
    form = np.empty((6 if slopes else 1, n), dtype=np.complex128)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cos_p, sin_p = np.cos(phi), np.sin(phi)
    half = 0.5 * length
    for i in range(n):
        level = cos_p * q[0, i] + sin_p * q[1, i]
        along = cos_t * level + sin_t * q[2, i]
        across = np.sqrt(max(qsq[i] - along*along, 1e-6))
        sine, cosine = np.sin(along * half), np.cos(along * half)
        if abs(along) * half < 1e-3:
            place = length * (1. - (along*half)**2 / 6.)
            by_along = -along * length**3 / 12.
        else:
            place = 2.*sine / along
            by_along = (length * cosine - place) / along
        dr, di, qr, qi, rr, ri, cr, ci = _slice(tables, across, a, c)
        total = complex(place*dr, place*di)
        if not slopes:
            for j in range(nodes.size):
                tau = 0.5 * (nodes[j] + 1.)
                rho = np.sqrt(1. - tau*tau)
                weight = a * weights[j] * np.cos(along * (half + a*tau))
                dr, di = _slice(tables, across, a*rho, c)[:2]
                total += complex(weight*dr, weight*di)
            form[0, i] = total
            continue
        by_a = complex(place*rr, place*ri)
        by_length = complex(cosine*dr, cosine*di)
        by_c = complex(place*cr, place*ci)
        slope_along = complex(by_along*dr, by_along*di)
        slope_across = complex(place*qr, place*qi)
        for j in range(nodes.size):
            tau = 0.5 * (nodes[j] + 1.)
            rho = np.sqrt(1. - tau*tau)
            angle = along * (half + a*tau)
            weight = weights[j] * np.cos(angle)
            swing = weights[j] * np.sin(angle)
            dr, di, qr, qi, rr, ri, cr, ci = _slice(tables, across, a*rho, c)
            disk = complex(dr, di)
            total += a*weight * disk
            by_a += ((weight - a*along*tau*swing) * disk
                     + a*weight*rho * complex(rr, ri))
            by_length -= 0.5 * a*along*swing * disk
            by_c += a*weight * complex(cr, ci)
            slope_along -= a*swing * (half + a*tau) * disk
            slope_across += a*weight * complex(qr, qi)
        # the axis turns: across changes so that q keeps its length
        turn = slope_along - slope_across * (along / across)
        form[0, i], form[1, i] = total, by_a
        form[2, i], form[3, i] = by_length, by_c
        form[4, i] = turn * (cos_t * q[2, i] - sin_t * level)
        form[5, i] = turn * cos_t * (cos_p * q[1, i] - sin_p * q[0, i])
    return form


def warm_up() -> None:
    '''Compile the kernel, or load it from the cache.'''
    one = np.ones(1)
    capsule_form(np.ones((3, 1)),
                 3.*one,
                 0.5,
                 1.,
                 0.3,
                 0.1,
                 0.1,
                 0.*one,
                 one,
                 TABLES,
                 True)
