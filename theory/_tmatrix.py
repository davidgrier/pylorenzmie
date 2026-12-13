'''T-matrix of a homogeneous axisymmetric particle.

The extended boundary condition method (EBCM) in the form that follows from
Lorentz reciprocity.  The basis (time dependence exp(-i omega t), normalized
spherical harmonics Y = P exp(i m phi) with real P) is::

    M_mn = z_n(kr) e^{i m phi} (0, i A, -B)
    N_mn = e^{i m phi} (n(n+1) (z_n/kr) P, (psi'/kr) B, i (psi'/kr) A)

with ``A = m P / sin(theta)``, ``B = dP/dtheta`` and ``psi = x z_n(x)``.
The incident field is the sum of ``a`` times the regular functions and the
scattered field is the sum of ``p`` times the outgoing ones, with ``p = T a``.
For a sphere ``T = diag(-b_n for M, -a_n for N)`` with the coefficients of
Bohren and Huffman.

For each azimuthal order ``m`` the matrix is ``T = -C^-1 RgQ Q^-1 C`` with
``C = diag(n(n+1))``, where ``Q`` and ``RgQ`` are the surface integrals of
the reciprocity form ``n . (E x h' - E' x h)`` over the particle, with
``h = curl E``.  Only ``m >= 0`` is computed: ``T(-m) = S T(m) S`` with
``S = diag(1, -1)`` over the ``(M, N)`` halves.

Double precision EBCM is accurate only while the matrix ``Q`` is not too
ill-conditioned, which for a rod of radius 0.5 μm is up to about 4 μm
overall (``k r_max`` of about 30).  :mod:`~pylorenzmie.theory.TMatrixLorenzMie`
chooses the truncation order and refuses larger particles.

Requires Numba.

Notes
-----
The code was written for this package and is not a port of the FORTRAN
codes of reference 3.  The size limit above was measured here, with the
chosen quadrature and normalization; reference 3 explains why the method
loses accuracy as the particle grows.

References
----------
1. P. C. Waterman, "Symmetry, unitarity, and geometry in electromagnetic
   scattering," *Physical Review D* **3**, 825-839 (1971).  The extended
   boundary condition method (T-matrix method).
2. M. I. Mishchenko, L. D. Travis and D. W. Mackowski, "T-matrix
   computations of light scattering by nonspherical particles: a review,"
   *Journal of Quantitative Spectroscopy and Radiative Transfer* **55**,
   535-575 (1996).  The method and its numerical aspects, including the
   instability for large or elongated particles.
3. M. I. Mishchenko and L. D. Travis, "Capabilities and limitations of a
   current FORTRAN implementation of the T-matrix method for randomly
   oriented, rotationally symmetric scatterers," *Journal of Quantitative
   Spectroscopy and Radiative Transfer* **60**, 309-324 (1998).  The
   limits of double precision for rotationally symmetric particles.
4. M. I. Mishchenko, L. D. Travis and A. A. Lacis, *Scattering,
   Absorption, and Emission of Light by Small Particles* (Cambridge
   University Press, 2002).  The T-matrix and the fields in vector
   spherical waves.
5. C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light
   by Small Particles* (Wiley, 1983), Chapter 4.  The vector spherical
   waves, the expansion of a plane wave, and the sphere, which the
   T-matrix reduces to.
'''

import numpy as np
from numba import njit
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.special import spherical_jn

Reals = NDArray[np.float64]
Complexes = NDArray[np.complex128]
#: Polar angles of the quadrature nodes, their weights, the distance of the
#: surface from the center there, and its derivative with respect to the
#: polar angle.
Profile = tuple[Reals, Reals, Reals, Reals]
#: ``{m: (orders, T)}`` with ``T`` of shape ``(2 N, 2 N)`` over the
#: ``N`` orders, ordered ``(M_n..., N_n...)``.
Blocks = dict[int, tuple[NDArray[np.intp], Complexes]]


@njit(cache=True, error_model='numpy')
def spherical_bessel_tables(nmax: int, x: Reals) -> tuple[Reals, Reals]:
    '''Spherical Bessel functions of the first and second kind.

    ``j_n`` is computed by the downward recurrence (stable for
    ``n > x``) from a start above the last order, and normalized with
    the Wronskian ``j_{n+1} y_n - j_n y_{n+1} = 1/x^2``, which has no
    zeros (the normalization with ``j_0 = sin(x)/x`` fails where
    ``sin(x) = 0``).  ``y_n`` is computed by the upward recurrence
    (stable).

    Parameters
    ----------
    nmax : int
        Highest order.
    x : numpy.ndarray, shape (npts,)
        Real, positive arguments.

    Returns
    -------
    j, y : numpy.ndarray, shape (nmax + 1, npts)
        The functions of orders 0 to ``nmax``.
    '''
    nn = len(x)
    j = np.empty((nmax + 1, nn))
    y = np.empty((nmax + 1, nn))
    start = nmax + 15 + int(6. * nmax ** (1. / 3.))
    for i in range(nn):
        xi = x[i]
        y[0, i] = -np.cos(xi) / xi
        y[1, i] = -np.cos(xi) / (xi * xi) - np.sin(xi) / xi
        for n in range(1, nmax):
            y[n + 1, i] = (2. * n + 1.) / xi * y[n, i] - y[n - 1, i]
        # downward: j_{n-1} = (2n + 1) / x j_n - j_{n+1}, from a tiny start
        jp1 = 0.
        jc = 1e-200
        if start <= nmax:
            j[start, i] = jc
        for n in range(start, 0, -1):
            jm1 = (2. * n + 1.) / xi * jc - jp1
            jp1 = jc
            jc = jm1
            if n - 1 <= nmax:
                j[n - 1, i] = jc
            if abs(jc) > 1e100:           # rescale, the stored values too
                jc *= 1e-100
                jp1 *= 1e-100
                for m in range(n - 1, nmax + 1):
                    j[m, i] *= 1e-100
        # Wronskian normalization at n = 0: j_1 y_0 - j_0 y_1 = 1 / x^2
        w = j[1, i] * y[0, i] - j[0, i] * y[1, i]
        c = 1. / (xi * xi * w)
        for n in range(nmax + 1):
            j[n, i] *= c
    return j, y


@njit(cache=True)
def angular_tables(nmax: int, theta: Reals) -> tuple[Reals, Reals]:
    '''Normalized associated Legendre functions and their derivatives.

    Parameters
    ----------
    nmax : int
        Highest order.
    theta : numpy.ndarray, shape (npts,)
        Polar angles, in radians, away from the poles.

    Returns
    -------
    P, B : numpy.ndarray, shape (nmax + 1, nmax + 1, npts)
        ``P[n, m, i]`` is the normalized associated Legendre function
        (``Y = P exp(i m phi)``, Condon-Shortley phase) and ``B[n, m, i]``
        its derivative with respect to ``theta``, for ``m = 0 .. n``.
    '''
    nn = len(theta)
    P = np.zeros((nmax + 1, nmax + 1, nn))
    B = np.zeros((nmax + 1, nmax + 1, nn))
    Q = np.zeros((nmax + 2, nmax + 2))
    for i in range(nn):
        ct, st = np.cos(theta[i]), np.sin(theta[i])
        Q[:, :] = 0.
        Q[0, 0] = np.sqrt(1. / (4. * np.pi))
        for m in range(1, nmax + 2):
            Q[m, m] = -np.sqrt((2. * m + 1.) / (2. * m)) * st * Q[m - 1, m - 1]
        for m in range(nmax + 1):
            Q[m + 1, m] = np.sqrt(2. * m + 3.) * ct * Q[m, m]
            for n in range(m + 2, nmax + 1):
                a = np.sqrt((4. * n * n - 1.) / (n * n - m * m))
                b = np.sqrt(((n - 1.) ** 2 - m * m)
                            / (4. * (n - 1.) ** 2 - 1.))
                Q[n, m] = a * (ct * Q[n - 1, m] - b * Q[n - 2, m])
        cot = ct / st
        for n in range(nmax + 1):
            for m in range(n + 1):
                P[n, m, i] = Q[n, m]
                B[n, m, i] = (m * cot * Q[n, m]
                              + np.sqrt((n - m) * (n + m + 1.)) * Q[n, m + 1])
    return P, B


def capsule_profile(a: float, length: float, nodes: int) -> Profile:
    '''Quadrature of the surface of a spherocylinder.

    The surface is the curve ``r(theta)`` in polar coordinates about the
    center, with ``theta`` the polar angle from the axis.  It has two
    hemispherical caps and a cylindrical side, and the second derivative
    of ``r`` is discontinuous where they join, so each is a panel of its
    own for a Gauss-Legendre rule (a sphere is one panel).

    Parameters
    ----------
    a : float
        Radius of the cylinder and the caps, in μm.
    length : float
        Straight length of the cylinder, in μm.
    nodes : int
        Number of nodes of each panel.

    Returns
    -------
    theta, weights, r, dr : numpy.ndarray
        The polar angles of the nodes, their weights, the distance of the
        surface from the center there and its derivative with respect to
        the polar angle.
    '''
    c = length / 2.
    x, wx = leggauss(nodes)
    t_cap = np.arctan2(a, c)               # where a cap meets the side
    edges = [0., np.pi] if c == 0. else [0., t_cap, np.pi - t_cap, np.pi]
    panels = list(zip(edges[:-1], edges[1:], strict=True))
    theta = np.concatenate([0.5 * (hi - lo) * x + 0.5 * (hi + lo)
                            for lo, hi in panels])
    weights = np.concatenate([0.5 * (hi - lo) * wx for lo, hi in panels])
    r = np.empty_like(theta)
    dr = np.empty_like(theta)
    if c == 0.:
        r[:] = a
        dr[:] = 0.
        return theta, weights, r, dr
    north = theta < t_cap
    south = theta > np.pi - t_cap
    side = ~(north | south)
    # a cap is the sphere of radius a about the point (0, 0, +-c): its
    # distance from the center along the polar angle t solves
    # |r e(t) -+ c z| = a
    for cap, sign in ((north, 1.), (south, -1.)):
        t = theta[cap]
        ct, st = np.cos(t), np.sin(t)
        root = np.sqrt(a * a - c * c * st * st)
        r[cap] = sign * c * ct + root
        dr[cap] = -sign * c * st * (1. + sign * c * ct / root)
    t = theta[side]
    r[side] = a / np.sin(t)
    dr[side] = -a * np.cos(t) / np.sin(t)**2
    return theta, weights, r, dr


def _complex_bessel(n: NDArray[np.intp],
                    rho: NDArray[np.complexfloating]
                    ) -> tuple[Complexes, Complexes]:
    '''``j_n(rho)`` and ``(rho j_n)'/rho`` for a complex argument.'''
    j = spherical_jn(n, rho)
    jp = spherical_jn(n, rho, derivative=True)
    return j, (j + rho * jp) / rho


def _tables(j: Reals,
            y: Reals | None,
            rho: Reals,
            n: NDArray[np.intp]) -> tuple:
    '''``(z_n, (rho z_n)'/rho)`` for ``n = 1 .. nmax`` from ``j`` and ``y``.

    Gives the pair for ``j`` and, if ``y`` is given, the pair for the
    Hankel function ``j + i y``.
    '''
    zj = j[1:]
    Dj = j[:-1] - n * zj / rho
    if y is None:
        return zj, Dj
    zh = j[1:] + 1j * y[1:]
    Dh = (j[:-1] + 1j * y[:-1]) - n * zh / rho
    return zj, Dj, zh, Dh


def bessel_tables(nmax: int,
                  k: float,
                  k1: complex,
                  profile: Profile) -> dict[str, tuple]:
    '''Spherical Bessel functions at the radii of the quadrature.

    They do not depend on ``m``.  Computed by recurrence for a real index
    and by SciPy for an absorbing particle.

    Parameters
    ----------
    nmax : int
        Highest order.
    k, k1 : float, complex
        Wave number outside and inside the particle, in rad/μm.
    profile : tuple
        The quadrature, from :func:`capsule_profile`.

    Returns
    -------
    tables : dict
        ``'in'``: ``(z_n, D_n)`` of the regular function of ``k1``;
        ``'j'`` and ``'h'``: the pairs of the regular and the outgoing
        function of ``k``; rows are ``n = 1 .. nmax``.
    '''
    r = profile[2]
    n = np.arange(1, nmax + 1)[:, None]
    rho = k * r[None, :]
    j, y = spherical_bessel_tables(nmax, np.ascontiguousarray(k * r))
    zj, Dj, zh, Dh = _tables(j, y, rho, n)
    if np.isreal(k1):
        rho1 = float(np.real(k1)) * r[None, :]
        j1, _ = spherical_bessel_tables(nmax, np.ascontiguousarray(rho1[0]))
        inner = _tables(j1, None, rho1, n)
    else:
        inner = _complex_bessel(n, k1 * r[None, :])
    return {'in': inner, 'j': (zj, Dj), 'h': (zh, Dh)}


def tmatrix_m(m: int,
              nmax: int,
              k: float,
              k1: complex,
              profile: Profile,
              tables: dict[str, tuple],
              angular: tuple[Reals, Reals]) -> tuple[NDArray[np.intp],
                                                     Complexes]:
    '''T-matrix block for the azimuthal order ``m``.

    Parameters
    ----------
    m : int
        Azimuthal order, not negative.
    nmax : int
        Highest order.
    k, k1 : float, complex
        Wave number outside and inside the particle, in rad/μm.
    profile : tuple
        The quadrature, from :func:`capsule_profile`.
    tables : dict
        The Bessel functions, from :func:`bessel_tables`.
    angular : tuple
        The Legendre functions, from :func:`angular_tables`.

    Returns
    -------
    orders, T : numpy.ndarray
        The orders ``n = max(1, m) .. nmax`` and the matrix of shape
        ``(2 N, 2 N)`` over them, ordered ``(M_n..., N_n...)``.
    '''
    th, w, r, dr = profile
    ns = np.arange(max(1, abs(m)), nmax + 1)
    P = angular[0][ns, abs(m), :]
    B = angular[1][ns, abs(m), :]
    A = m * P / np.sin(th)[None, :]
    N = len(ns)
    n = ns[:, None]
    nn1 = n * (n + 1.)
    st = np.sin(th)
    wr = w * r * r * st
    wt = -w * r * dr * st
    s = (-1.)**m
    # The fields of the surface integrals, by order.  The magnetic field is
    # the curl of the electric one, which swaps the two types of wave and
    # multiplies by the wave number, so only two sets are needed.
    rows = ns - 1
    J, D1 = (t[rows] for t in tables['in'])
    R1 = J / (k1 * r[None, :])
    zero = np.zeros_like(J)
    Ein = {1: (zero, 1j * A * J, -B * J),
           2: (nn1 * R1 * P, D1 * B, 1j * D1 * A)}
    Hin = {1: tuple(k1 * v for v in Ein[2]),
           2: tuple(k1 * v for v in Ein[1])}
    Ap, Bp, Pp = -s * A, s * B, s * P

    def test_functions(kind: str) -> dict[int, tuple[Complexes, ...]]:
        '''Electric fields of the test waves (of ``kind``) by type.'''
        Z, D = (t[rows] for t in tables[kind])
        R = Z / (k * r[None, :])
        return {1: (zero, 1j * Ap * Z, -Bp * Z),
                2: (nn1 * R * Pp, D * Bp, 1j * D * Ap)}

    # Every term of Q is a row set (weighted test function) times a column
    # set (field function), summed over the quadrature points:
    #   Q[tp, t] = sum_q  hq2 wr ev1 - hq1 wr ev2 + hq0 wt ev2 - hq2 wt ev0
    #                   - ep1 wr hv2 + ep2 wr hv1 - ep2 wt hv0 + ep0 wt hv2
    # so the eight terms are the blocks of two matrices that are put side by
    # side along the quadrature, and one product makes every block of Q for
    # the outgoing ('h') and the regular ('j') test waves.
    left = []
    for kind in ('h', 'j'):
        Ep = test_functions(kind)
        for tp in (1, 2):
            ep, hq = Ep[tp], tuple(k * v for v in Ep[3 - tp])
            left.append(np.concatenate(
                [hq[2] * wr, -hq[1] * wr, hq[0] * wt, -hq[2] * wt,
                 -ep[1] * wr, ep[2] * wr, -ep[2] * wt, ep[0] * wt], axis=1))
    right = []
    for t in (1, 2):
        ev, hv = Ein[t], Hin[t]
        right.append(np.concatenate(
            [ev[1], ev[2], ev[2], ev[0], hv[2], hv[1], hv[0], hv[2]],
            axis=1))
    product: Complexes = np.asarray(
        np.concatenate(left) @ np.concatenate(right).T, dtype=complex)
    Q, RgQ = product[:2 * N], product[2 * N:]
    X: Complexes = np.linalg.solve(Q.T, RgQ.T).T          # RgQ Q^-1
    c = np.concatenate([nn1[:, 0], nn1[:, 0]])
    return ns, -X * c[None, :] / c[:, None]


def tmatrix(nmax: int,
            k: float,
            k1: complex,
            profile: Profile) -> Blocks:
    '''T-matrix of an axisymmetric particle in the frame of its axis.

    Parameters
    ----------
    nmax : int
        Highest order.
    k, k1 : float, complex
        Wave number outside and inside the particle, in rad/μm.
    profile : tuple
        The quadrature, from :func:`capsule_profile`.

    Returns
    -------
    blocks : dict
        ``{m: (orders, T)}`` for ``m = -nmax .. nmax``.
    '''
    tables = bessel_tables(nmax, k, k1, profile)
    angular = angular_tables(nmax, profile[0])
    out: Blocks = {}
    for m in range(nmax + 1):
        ns, T = tmatrix_m(m, nmax, k, k1, profile, tables, angular)
        out[m] = (ns, T)
        if m:
            sign = np.r_[np.ones(len(ns)), -np.ones(len(ns))]
            out[-m] = (ns, T * sign[:, None] * sign[None, :])
    return out
