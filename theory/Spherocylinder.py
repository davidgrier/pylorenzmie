'''Homogeneous spherocylinder, a rod with hemispherical caps.

A :class:`Spherocylinder` is the shape of a rod-like bacterium: a cylinder of
radius ``a_p`` and straight length ``l_p`` with a hemisphere of the same
radius at each end.  Its axis points along the director whose inclination
``theta`` is measured from the imaging plane and whose azimuth ``phi`` is
measured from the x axis of the camera, along which the illumination is
polarized unless ``Instrument.polarization`` says otherwise.

A spherocylinder has no Mie coefficients.  Its scattered field comes from
the T-matrix of the particle, which
:class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie` computes.

Lengths are in micrometers, positions in pixels and angles in radians, as
everywhere in the package.

See Also
--------
~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie : calculator of the
    hologram of a spherocylinder.
~pylorenzmie.theory.Sphere.Sphere : homogeneous sphere.

Notes
-----
The orientation is a director, so ``u`` and ``-u`` are the same axis, and its
angles differ from those of Wang, Garmann and Manoharan (reference 1), who
follow a cell in the direction of its travel: their polar angle is measured
from the optical axis (``pi/2 - theta`` here), and their azimuth from the
laboratory y axis, where ``phi`` is measured from the x axis.

References
----------
1. A. Wang, R. F. Garmann and V. N. Manoharan, "Tracking E. coli runs and
   tumbles with scattering solutions and digital holographic microscopy,"
   *Optics Express* **24**, 23719-23725 (2016).
   Holograms of swimming *E. coli* fitted with a scattering model of a
   spherocylinder, the shape of this class.
2. A. Wang, T. G. Dimiduk, J. Fung, S. Razavi, I. Kretzschmar, K. Chaudhary
   and V. N. Manoharan, "Using the discrete dipole approximation and
   holographic microscopy to measure rotational dynamics of non-spherical
   colloidal particles," *Journal of Quantitative Spectroscopy and Radiative
   Transfer* **146**, 499-509 (2014).
   The same method for silica rods, which diffuse as spherocylinders do.
3. F. C. Cheong, C. C. Wong, Y. Gao, M. H. Nai, Y. Cui, S. Park, L. J.
   Kenney and C. T. Lim, "Rapid, high-throughput tracking of bacterial
   motility in 3D via phase-contrast holographic video microscopy,"
   *Biophysical Journal* **108**, 1248-1256 (2015).
   Three-dimensional tracking of bacteria, *E. coli* among them, with
   phase-contrast holographic microscopy.
4. S. A. Matthews *et al.*, "Real-time 3D tracking of swimming microbes
   using digital holographic microscopy and deep learning," *PLoS ONE*
   **19**, e0301182 (2024).
   Fast detection of swimming microbes in holograms by a neural network.
'''

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pylorenzmie.lib.lmtypes import Coefficients, Properties
from pylorenzmie.theory.Particle import Particle


def director(theta: float, phi: float) -> NDArray[np.float64]:
    '''Unit vector along an axis of given inclination and azimuth.

    Parameters
    ----------
    theta : float
        Inclination from the imaging plane, in radians.
    phi : float
        Azimuth from the x axis of the camera, in radians.

    Returns
    -------
    u : numpy.ndarray, shape (3,)
        ``(cos(phi) cos(theta), sin(phi) cos(theta), sin(theta))``.
    '''
    return np.array([np.cos(phi) * np.cos(theta),
                     np.sin(phi) * np.cos(theta),
                     np.sin(theta)])


def canonical(theta: float, phi: float) -> tuple[float, float]:
    '''The canonical form of the orientation of a director.

    ``(theta, phi)`` and ``(-theta, phi + pi)`` are the same particle.
    The canonical form has ``theta`` in ``[-pi/2, pi/2]`` and ``phi`` in
    ``(-pi/2, pi/2]``.  The particle that has the opposite sign of the tilt
    (``-theta`` at the same ``phi``) is its mirror state, not the same one.

    Parameters
    ----------
    theta, phi : float
        Inclination and azimuth, in radians.

    Returns
    -------
    theta, phi : float
        The same director in canonical form.
    '''
    u = director(theta, phi)
    if u[0] < -1e-12 or (abs(u[0]) <= 1e-12 and u[1] < 0.):
        u = -u
    theta = float(np.arcsin(np.clip(u[2], -1., 1.)))
    return theta, float(np.arctan2(u[1], u[0]))


@dataclass
class Spherocylinder(Particle):
    '''Homogeneous spherocylinder.

    The axis of the particle is a director: ``(theta, phi)`` and
    ``(-theta, phi + pi)`` describe the same particle, and the two
    particles that differ in the sign of the tilt, ``theta`` and
    ``-theta`` at the same ``phi``, make nearly the same hologram.

    Attributes
    ----------
    a_p : float
        Radius of the cylinder and of the caps, in μm. Default: 0.5.
    l_p : float
        Straight length of the cylinder, in μm.  The length overall is
        ``l_p + 2 a_p``, and ``l_p = 0`` is a sphere. Default: 2.
    n_p : float
        Refractive index. Default: 1.38.
    k_p : float
        Absorption coefficient. Default: 0.
    theta : float
        Inclination of the axis from the imaging plane, in radians: 0 for
        an axis in the plane and pi/2 for one along the optical axis.
        Default: 0.
    phi : float
        Azimuth of the projection of the axis on the imaging plane,
        measured from the x axis of the camera,
        in radians. Default: 0.
    '''

    a_p: float = 0.5
    l_p: float = 2.
    n_p: float = 1.38
    k_p: float = 0.
    theta: float = 0.
    phi: float = 0.

    @Particle.properties.getter
    def properties(self) -> Properties:
        return {**super().properties,
                'a_p': self.a_p,
                'l_p': self.l_p,
                'n_p': self.n_p,
                'k_p': self.k_p,
                'theta': self.theta,
                'phi': self.phi}

    @property
    def length(self) -> float:
        '''Length of the particle overall, ``l_p + 2 a_p``, in μm.

        Returns
        -------
        float
        '''
        return self.l_p + 2. * self.a_p

    @property
    def volume(self) -> float:
        '''Volume of the particle, in μm³.

        Returns
        -------
        float
        '''
        return np.pi * self.a_p**2 * self.l_p + 4. * np.pi * self.a_p**3 / 3.

    @property
    def u(self) -> NDArray[np.float64]:
        '''Unit vector along the axis, in the frame of the instrument.

        Returns
        -------
        numpy.ndarray, shape (3,)
            ``(cos(phi) cos(theta), sin(phi) cos(theta), sin(theta))``.
            The vector and its negative are the same director.
        '''
        return director(self.theta, self.phi)

    def ab(self,
           n_m: float | complex = 1.+0.j,
           wavelength: float = 0.532) -> Coefficients:
        '''Refused: a spherocylinder has no Mie coefficients.

        Raises
        ------
        TypeError
            Always.  A calculator that sums Mie series would compute the
            hologram of a sphere and say nothing; use
            :class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie`.
        '''
        raise TypeError('a Spherocylinder has no Mie coefficients: use '
                        'pylorenzmie.theory.TMatrixLorenzMie')
