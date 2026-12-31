'''The field of a sphere at any point, from its values along two lines.

The field that a sphere scatters is known everywhere in a plane from its
values along two lines through the center of the hologram, one along the
polarization of the light and one across it:

- along the polarization, the field has a component along the polarization
  and one along the axis;
- across it, only the component along the polarization.

The component along the axis and the mixture of the two others vary with the
polar angle as a cosine and as products of a sine and a cosine.
:func:`field_at` looks up the lines, without the phase of a spherical wave,
which would need a much finer grid.

The function is compiled with Numba when it is installed, and is NumPy, half
as fast, when it is not: the numbers are the same.
'''

import numpy as np

from pylorenzmie.lib.lmtypes import Field

try:
    from numba import njit
except ImportError:                     # Numba is an optional extra
    def njit(*args, **kwargs):
        '''Stand in for :func:`numba.njit` when Numba is not installed.

        Returns
        -------
        decorator : callable
            A decorator that returns the function that it decorates.
        '''
        return lambda function: function


@njit(fastmath=True, cache=True)
def spherical_wave(k: float, r: np.ndarray, z_p: float) -> np.ndarray:
    '''Phase factor of a spherical wave, relative to that at the center.

    Parameters
    ----------
    k : float
        Wavenumber in the medium [1/pixels].
    r : numpy.ndarray
        Distances from the center of the hologram [pixels].
    z_p : float
        Height of the source [pixels].

    Returns
    -------
    wave : numpy.ndarray
        Complex numbers of magnitude 1.
    '''
    phase = k * (np.sqrt(r * r + z_p * z_p) - z_p)
    return np.cos(phase) + 1j * np.sin(phase)


@njit(fastmath=True, cache=True)
def field_at(lines: Field,
             spacing: float,
             k: float,
             x: np.ndarray,
             y: np.ndarray,
             z_p: float) -> Field:
    '''Field of a sphere at points of the image.

    Parameters
    ----------
    lines : numpy.ndarray, shape (3, m)
        At the distances ``spacing * (j - 1)`` from the center: the component
        along the polarization on the line along it, the same component on
        the line across it, and the component along the axis on the line
        along the polarization.  All without the phase of
        :func:`spherical_wave`.
    spacing : float
        Distance between the points of the lines [pixels].
    k : float
        Wavenumber in the medium [1/pixels].
    x, y : numpy.ndarray
        Displacements from the center along the polarization and across it
        [pixels].
    z_p : float
        Height of the sphere [pixels].

    Returns
    -------
    field : numpy.ndarray, shape (3, n)
        Components along the polarization, across it and along the axis.
    '''
    r = np.sqrt(x * x + y * y)
    t = r / spacing
    j = np.minimum(t.astype(np.int64), lines.shape[1] - 4)
    t = t - j
    # cubic interpolation of Catmull and Rom
    w0 = t * (t * (1. - 0.5 * t) - 0.5)
    w1 = t * t * (1.5 * t - 2.5) + 1.
    w2 = t * (t * (2. - 1.5 * t) + 0.5)
    w3 = t * t * (0.5 * t - 0.5)
    wave = spherical_wave(k, r, z_p)
    safe = np.maximum(r, 1e-9)
    c = np.where(r > 1e-9, x / safe, 1.)
    s = y / safe
    p = lines[0]
    along = (w0 * p[j] + w1 * p[j + 1] + w2 * p[j + 2] + w3 * p[j + 3]) * wave
    p = lines[1]
    across = (w0 * p[j] + w1 * p[j + 1] + w2 * p[j + 2] + w3 * p[j + 3]) * wave
    p = lines[2]
    axial = (w0 * p[j] + w1 * p[j + 1] + w2 * p[j + 2] + w3 * p[j + 3]) * wave
    field = np.empty((3, len(r)), np.complex128)
    field[0] = along * c * c + across * s * s
    field[1] = (along - across) * c * s
    field[2] = axial * c
    return field
