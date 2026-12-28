'''Plane-wave coefficients and the scattered field of an axisymmetric
particle from its T-matrix.

The conventions are those of :mod:`~pylorenzmie.theory._tmatrix`.  The
particle frame has its z axis along the axis of the particle.  The kernel
evaluates the sum over ``(m, n)`` at every point with the recurrences of the
Legendre functions and of the spherical Hankel functions, so that nothing
is tabulated per point.  The terms of ``+m`` and ``-m`` share the
Legendre functions.

Requires Numba.

References
----------
1. M. I. Mishchenko, L. D. Travis and A. A. Lacis, *Scattering,
   Absorption, and Emission of Light by Small Particles* (Cambridge
   University Press, 2002).  The T-matrix and the fields in vector
   spherical waves.
2. M. I. Mishchenko, L. D. Travis and D. W. Mackowski, "T-matrix
   computations of light scattering by nonspherical particles: a review,"
   *Journal of Quantitative Spectroscopy and Radiative Transfer* **55**,
   535-575 (1996).  The method and its numerical aspects, including the
   instability for large or elongated particles.
3. C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light
   by Small Particles* (Wiley, 1983), Chapter 4.  The vector spherical
   waves, the expansion of a plane wave, and the sphere, which the
   T-matrix reduces to.
'''

from collections.abc import Callable

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from pylorenzmie.theory._tmatrix import Blocks, angular_tables

Reals = NDArray[np.float64]
Complexes = NDArray[np.complex128]
#: Recurrence coefficients of the Legendre functions, from
#: :func:`coefficient_tables`.
Tables = tuple[Reals, Reals, Reals, Reals, Reals]
#: ``kernel(pts, side, cM, cN, k, nmax, a, b, c, d, e)``
Kernel = Callable[[Reals, Reals, Complexes, Complexes, float, int,
                   Reals, Reals, Reals, Reals, Reals], Complexes]


def frame(u: Reals) -> Reals:
    '''Rotation matrix from the frame of a particle to the lab frame.

    Parameters
    ----------
    u : numpy.ndarray, shape (3,)
        Direction of the axis of the particle in the lab frame.

    Returns
    -------
    R : numpy.ndarray, shape (3, 3)
        Its columns are the axes of the particle frame in lab coordinates,
        the third being ``u``.  A lab vector ``v`` is ``R.T @ v`` in the
        particle frame.
    '''
    u = np.asarray(u, float) / np.linalg.norm(u)
    ref = np.array([0., 0., 1.]) if abs(u[2]) < 0.99 \
        else np.array([1., 0., 0.])
    e1 = np.cross(ref, u)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return np.column_stack([e1, e2, u])


def plane_wave_dense(nmax: int,
                     khat: Reals,
                     ehat: Reals) -> tuple[Complexes, Complexes]:
    '''Coefficients of a plane wave in the regular vector spherical waves.

    Parameters
    ----------
    nmax : int
        Highest order.
    khat : numpy.ndarray, shape (3,)
        Direction of propagation, in the particle frame.
    ehat : numpy.ndarray, shape (3,)
        Polarization, in the particle frame.

    Returns
    -------
    alpha, beta : numpy.ndarray, shape (2 nmax + 1, nmax + 1)
        The coefficients of the ``M`` and the ``N`` waves, indexed by
        ``[m + nmax, n]``; the entries with ``n < max(1, |m|)`` are
        meaningless and are left out by the caller.
    '''
    kx, ky, kz = khat
    th = np.arccos(np.clip(kz, -1., 1.))
    ph = np.arctan2(ky, kx)
    that = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph),
                     -np.sin(th)])
    phat = np.array([-np.sin(ph), np.cos(ph), 0.])
    et, ep = ehat @ that, ehat @ phat
    tq = min(max(th, 1e-9), np.pi - 1e-9)       # keep off the poles
    P, B = angular_tables(nmax, np.array([tq]))
    st = np.sin(tq)
    m = np.arange(-nmax, nmax + 1)
    mu = np.abs(m)
    sign = np.where((m < 0) & (mu % 2 == 1), -1., 1.)[:, None]
    Pn = sign * P[:, mu, 0].T                   # [m, n]
    Bn = sign * B[:, mu, 0].T
    A = m[:, None] * Pn / st
    n = np.arange(nmax + 1, dtype=float)
    nn1 = np.maximum(n * (n + 1.), 1.)          # n = 0 is never used
    pref = (4. * np.pi * (1j) ** np.arange(nmax + 1) / nn1)[None, :] \
        * np.exp(-1j * m * ph)[:, None]
    alpha = pref * (-Bn * ep - 1j * A * et)
    beta = -1j * pref * (Bn * et - 1j * A * ep)
    return alpha, beta


def plane_wave_coeffs(nmax: int,
                      khat: Reals,
                      ehat: Reals) -> Blocks:
    '''Coefficients of a plane wave in the regular vector spherical waves.

    Parameters
    ----------
    nmax : int
        Highest order.
    khat : numpy.ndarray, shape (3,)
        Direction of propagation, in the particle frame.
    ehat : numpy.ndarray, shape (3,)
        Polarization, in the particle frame.

    Returns
    -------
    coefficients : dict
        ``{m: (orders, c)}`` for ``m = -nmax .. nmax``, with ``c`` the
        coefficients of the ``M`` waves followed by those of the ``N``
        waves, to be multiplied by the blocks of the T-matrix.
    '''
    alpha, beta = plane_wave_dense(nmax, khat, ehat)
    out: Blocks = {}
    for m in range(-nmax, nmax + 1):
        ns = np.arange(max(1, abs(m)), nmax + 1)
        out[m] = (ns, np.concatenate([alpha[m + nmax, ns],
                                      beta[m + nmax, ns]]))
    return out


def pack(coefficients: Blocks, nmax: int) -> tuple[Complexes, Complexes]:
    '''Arrange the coefficients of the scattered wave for the kernel.

    Parameters
    ----------
    coefficients : dict
        ``{m: (orders, c)}``, ``c`` the coefficients of the ``M`` waves
        followed by those of the ``N`` waves.
    nmax : int
        Highest order.

    Returns
    -------
    cM, cN : numpy.ndarray, shape (2 nmax + 1, nmax + 1)
        Indexed by ``[m + nmax, n]``.
    '''
    cM = np.zeros((2 * nmax + 1, nmax + 1), np.complex128)
    cN = np.zeros_like(cM)
    for m, (ns, c) in coefficients.items():
        N = len(ns)
        cM[m + nmax, ns] = c[:N]
        cN[m + nmax, ns] = c[N:]
    return cM, cN


def coefficient_tables(nmax: int) -> Tables:
    '''Recurrence coefficients of the normalized Legendre functions.

    The coefficients do not depend on the point, so the kernel is given
    them instead of computing the square roots at every point.

    Parameters
    ----------
    nmax : int
        Highest order.

    Returns
    -------
    a, b, c, d, e : numpy.ndarray
        ``a[n, m]`` and ``b[n, m]`` for ``P_n^m = a (cos(t) P_{n-1}^m -
        b P_{n-2}^m)``; ``c[n, m] = sqrt((n - m)(n + m + 1))``;
        ``d[m] = sqrt((2m + 1) / (2m))`` and ``e[m] = sqrt(2m + 3)``.
    '''
    n = np.arange(nmax + 2)[:, None].astype(float)
    m = np.arange(nmax + 2)[None, :].astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        a = np.sqrt((4. * n * n - 1.) / (n * n - m * m))
        b = np.sqrt(((n - 1.) ** 2 - m * m) / (4. * (n - 1.) ** 2 - 1.))
        c = np.sqrt(np.maximum((n - m) * (n + m + 1.), 0.))
    d = np.sqrt((2. * m[0] + 1.) / np.maximum(2. * m[0], 1.))
    e = np.sqrt(2. * m[0] + 3.)
    return np.nan_to_num(a), np.nan_to_num(b), c, d, e


def make_kernel(parallel: bool) -> Kernel:
    '''Compile the kernel of the scattered field.

    Parameters
    ----------
    parallel : bool
        If True, the loop over points is a ``prange`` and runs on all
        Numba threads; otherwise it is an ordinary loop.

    Returns
    -------
    kernel : numba.core.registry.CPUDispatcher
        ``kernel(pts, side, cM, cN, k, nmax, a, b, c, d, e)``, which returns
        the Cartesian field, shape ``(3, npts)``, at the points ``pts`` (in
        the particle frame, in μm) of the waves with the coefficients ``cM``
        and ``cN`` (:func:`pack`) at wave number ``k``.  ``side`` is 1. for
        a point that the light reaches after the particle, where the
        scattered wave diverges, and -1. for one before it.  The image of
        the particle in such a plane is a wave that converges on it: that
        of the spherical Hankel functions of the second kind.
    '''
    loop = prange if parallel else range

    @njit(cache=True, parallel=parallel, error_model='numpy', fastmath=True)
    def kernel(pts: Reals,
               side: Reals,
               cM: Complexes,
               cN: Complexes,
               k: float,
               nmax: int,
               a: Reals,
               b: Reals,
               c: Reals,
               d: Reals,
               e: Reals) -> Complexes:
        npts = pts.shape[1]
        out = np.zeros((3, npts), np.complex128)
        nn1 = np.empty(nmax + 1)
        for n in range(nmax + 1):
            nn1[n] = n * (n + 1.)
        for i in loop(npts):
            x, y, z = pts[0, i], pts[1, i], pts[2, i]
            r = np.sqrt(x * x + y * y + z * z)
            th = min(max(np.arccos(z / r), 1e-7), np.pi - 1e-7)
            ph = np.arctan2(y, x)
            rho = k * r
            ct, st = np.cos(th), np.sin(th)
            cot = ct / st
            # spherical Hankel functions, and what depends on n only
            h = np.empty(nmax + 1, np.complex128)
            s = side[i]
            wave = np.exp(1j * s * rho) / rho
            h[0] = -1j * s * wave
            h[1] = h[0] / rho - wave
            for n in range(1, nmax):
                h[n + 1] = (2. * n + 1.) / rho * h[n] - h[n - 1]
            hr = np.empty(nmax + 1, np.complex128)    # n(n+1) h_n / rho
            ih = np.empty(nmax + 1, np.complex128)    # i h_n
            D = np.empty(nmax + 1, np.complex128)     # h_{n-1} - n h_n / rho
            iD = np.empty(nmax + 1, np.complex128)
            for n in range(1, nmax + 1):
                hr[n] = nn1[n] * h[n] / rho
                ih[n] = 1j * h[n]
                D[n] = h[n - 1] - n / rho * h[n]
                iD[n] = 1j * D[n]
            # Legendre functions
            Q = np.zeros((nmax + 2, nmax + 2))
            Q[0, 0] = 0.28209479177387814            # sqrt(1 / 4 pi)
            for m in range(1, nmax + 2):
                Q[m, m] = -d[m] * st * Q[m - 1, m - 1]
            for m in range(nmax + 1):
                Q[m + 1, m] = e[m] * ct * Q[m, m]
                for n in range(m + 2, nmax + 1):
                    Q[n, m] = a[n, m] * (ct * Q[n - 1, m]
                                         - b[n, m] * Q[n - 2, m])
            Er = 0j
            Et = 0j
            Ep = 0j
            eph = np.exp(1j * ph)
            ephm = 1. + 0j                            # e^{i m phi}, m >= 0
            for mu in range(nmax + 1):
                # the terms of +mu and -mu share P and B:
                # P(-mu) = (-1)^mu P(mu), B likewise, and A = m P / sin
                # changes sign with m
                sg = 1. if mu % 2 == 0 else -1.
                ep = ephm
                em = np.conj(ephm)
                sEr = 0j
                sEt1 = 0j      # sum of cM i h P   (times m / sin)
                sEt2 = 0j      # sum of cN D B
                sEp1 = 0j      # sum of cM h B
                sEp2 = 0j      # sum of cN i D P   (times m / sin)
                tEr = 0j
                tEt1 = 0j
                tEt2 = 0j
                tEp1 = 0j
                tEp2 = 0j
                for n in range(max(1, mu), nmax + 1):
                    P = Q[n, mu]
                    B = mu * cot * P + c[n, mu] * Q[n, mu + 1]
                    cm = cM[mu + nmax, n]
                    cn = cN[mu + nmax, n]
                    sEr += cn * hr[n] * P
                    sEt1 += cm * ih[n] * P
                    sEt2 += cn * D[n] * B
                    sEp1 += cm * h[n] * B
                    sEp2 += cn * iD[n] * P
                    if mu > 0:
                        cm = cM[-mu + nmax, n]
                        cn = cN[-mu + nmax, n]
                        tEr += cn * hr[n] * P
                        tEt1 += cm * ih[n] * P
                        tEt2 += cn * D[n] * B
                        tEp1 += cm * h[n] * B
                        tEp2 += cn * iD[n] * P
                f = mu / st
                Er += sEr * ep
                Et += (f * sEt1 + sEt2) * ep
                Ep += (-sEp1 + f * sEp2) * ep
                if mu > 0:
                    Er += sg * tEr * em
                    Et += sg * (-f * tEt1 + tEt2) * em
                    Ep += sg * (-tEp1 - f * tEp2) * em
                ephm = ephm * eph
            sp, cp = np.sin(ph), np.cos(ph)
            out[0, i] = Er * st * cp + Et * ct * cp - Ep * sp
            out[1, i] = Er * st * sp + Et * ct * sp + Ep * cp
            out[2, i] = Er * ct - Et * st
        return out

    return kernel
