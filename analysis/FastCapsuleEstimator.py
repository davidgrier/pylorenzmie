'''A fast fit of the hologram of a rod-like cell, for light it scatters weakly.
'''

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.fft import ifft2
from scipy.special import j0, j1

from pylorenzmie.reconstruction import RayleighSommerfeld, Region
from pylorenzmie.theory.Instrument import Instrument
from pylorenzmie.theory.Spherocylinder import canonical

_NAMES = ('x_p', 'y_p', 'z_p', 'a_p', 'l_p', 'n_p', 'theta', 'phi',
          'spherical')
_X, _Y, _Z, _A, _L, _N, _THETA, _PHI, _SPHERICAL = range(9)
# lengths in μm, and the index relative to that of the medium
_SCALE = np.array([.05, .05, .5, .05, .3, .01, .2, .2, .3])
_LOWER = np.array([-3., -3., -90., .2, 0., .002, -1.6, -99., -6.])
_UPPER = np.array([3., 3., 90., 1., 6., .2, 1.6, 99., 6.])
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)
_STEP = 1e-4            # of the derivatives by the shape and orientation


def _disk(q: NDArray, r: float, c: float) -> tuple[NDArray, NDArray]:
    '''Transform across a slice of radius r, and its derivative by c.

    The slice is seen from its side, as a strip of thickness
    ``t = 2 sqrt(r^2 - s^2)``: these are the transforms of ``t``, ``t^2 / 2``
    and ``t^3 / 6`` by ``s``.
    '''
    x = q * r
    bessel = j1(x)
    first = 2.*np.pi * r * bessel / q
    second = 8. * _cubic(x) * r**3
    third = 4.*np.pi * r**4 * _quadratic(x, bessel)
    return (first + 1j * c * second - c**2 * third,
            1j * second - 2.*c * third)


def _cubic(x: NDArray) -> NDArray:
    '''(sin x - x cos x) / x^3, which is 1/3 at 0.'''
    small = x < 0.05
    y = np.where(small, 1., x)
    return np.where(small,
                    1./3. - x**2 / 30.,
                    (np.sin(y) - y*np.cos(y)) / y**3)


def _quadratic(x: NDArray, bessel: NDArray) -> NDArray:
    '''J_2(x) / x^2, which is 1/8 at 0.'''
    small = x < 0.05
    y = np.where(small, 1., x)
    return np.where(small,
                    1./8. - x**2 / 96.,
                    (2.*bessel / y - j0(y)) / y**2)


class _Model:
    '''Hologram of a capsule that delays the light a little.

    The spectrum of the scattered field is the transform of the shape of the
    cell on the sphere of the wavevectors that light can have.
    '''

    def __init__(self, optics: RayleighSommerfeld, region: Region) -> None:
        instrument = optics.instrument
        k = self.k = optics.wavenumber
        self.n_m = instrument.n_m
        qx, qy, kz = optics.frequencies(region)
        self.inside = np.flatnonzero(np.isfinite(kz))
        qx, qy, kz = (q.ravel()[self.inside] for q in (qx, qy, kz))
        self.q = np.array([qx, qy, -kz])
        self.qsq = np.sum(self.q**2, axis=0)
        along = (qx * np.cos(instrument.polarization) +
                 qy * np.sin(instrument.polarization)) / k
        self.factor = (0.5j * k**2 / (kz + k) * (1. - along**2) *
                       np.exp(1j * (qx + qy) * region.axis[0])
                       / region.spacing**2)
        self.slope = np.sqrt(qx**2 + qy**2) / (kz + k)
        self.edge = float(np.hypot(region.axis, region.axis[:, None])[
            region.usable].max())
        # light that lands farther out comes back in on the other side
        self.far = 2.*abs(float(region.axis[0])) - self.edge
        self.n = len(region.axis)
        self.pixels = np.flatnonzero(region.usable)
        rows, cols = np.divmod(self.pixels, self.n)
        self.x, self.y = region.axis[cols], region.axis[rows]
        self.data = region.data.ravel()[self.pixels]
        # phase of the spherical aberration, as in theory.Aberrated
        self.seidel = 8.*np.pi * self.n_m**4

    def shape(self,
              a: float,
              length: float,
              dn: float,
              theta: float,
              phi: float) -> tuple[NDArray, NDArray]:
        '''Transform of the phase that the capsule adds, over that phase.

        The light is delayed by ``c t`` where it crosses a thickness ``t``, and
        its field is ``exp(i c t) - 1``.  This has the first three orders in
        ``c``: the first is the volume of the capsule.  The second value is
        the derivative by ``c``.
        '''
        qx, qy, qz = self.q
        along = (np.cos(theta) * (np.cos(phi) * qx + np.sin(phi) * qy)
                 + np.sin(theta) * qz)
        across = np.sqrt(np.maximum(self.qsq - along**2, 1e-6))
        c = self.k * dn / self.n_m
        cylinder = length * np.sinc(along * length / (2.*np.pi))
        total, slope = (cylinder * part for part in _disk(across, a, c))
        places = 0.5 * a * (_NODES + 1.)
        for t, weight in zip(places, a * _WEIGHTS, strict=True):
            place = weight * np.cos(along * (0.5 * length + t))
            r = np.sqrt(a**2 - t**2)            # of a disk within the caps
            disk, disk_slope = _disk(across, r, c)
            total += place * disk
            slope += place * disk_slope
        return total, slope

    def landing(self, z: float | NDArray) -> NDArray:
        '''Leaves out the light that lands beyond the region.'''
        reach = (self.far - self.slope * abs(z)) / (self.far - self.edge)
        return np.sin(0.5*np.pi * np.clip(reach, 0., 1.))**2

    def transform(self, spectra: NDArray) -> NDArray:
        '''Fields at the usable pixels.'''
        padded = np.zeros((len(spectra), self.n**2), dtype=complex)
        padded[:, self.inside] = spectra
        fields = np.asarray(ifft2(padded.reshape(-1, self.n, self.n)))
        return fields.reshape(len(spectra), -1)[:, self.pixels]

    def evaluate(self,
                 p: NDArray,
                 free: NDArray | None = None) -> tuple[NDArray, NDArray]:
        '''The hologram minus 1, and its derivatives by the free parameters.'''
        x, y, z, a, length, dn, theta, phi, spherical = p
        m = 1. + dn / self.n_m
        wave = (self.factor * self.landing(z) * (m**2 - 1.)
                * np.exp(-1j * (np.array([x, y, z]) @ self.q)))
        form, slope = self.shape(a, length, dn, theta, phi)
        spectra = [wave * form]
        for n in () if free is None else free:
            if n <= _Z:
                spectra.append(-1j * self.q[n] * spectra[0])
            elif n == _N:
                spectra.append((spectra[0] * 2.*m / (m**2 - 1.)
                                + wave * slope * self.k) / self.n_m)
            elif n != _SPHERICAL:
                moved = p.copy()
                moved[n] += _STEP
                change = self.shape(*moved[3:8])[0] - form
                spectra.append(wave * change / _STEP)
        fields = self.transform(np.array(spectra))
        dx, dy = self.x - x, self.y - y
        rsq = dx**2 + dy**2
        distance = rsq + z**2
        u = rsq / distance
        fields *= np.exp(1j * spherical * self.seidel * u**2)
        scattered = fields[0]
        hologram = 2.*scattered.real + np.abs(scattered)**2
        if free is None:
            return hologram, np.empty((0, len(hologram)))
        rate = 2.*u * 1j * spherical * self.seidel * scattered
        rows, used = [], 1
        for n in free:
            if n == _SPHERICAL:
                change = 1j * self.seidel * u**2 * scattered
            else:
                change = fields[used]
                used += 1
                if n == _Z:
                    change = change - rate * 2.*z * rsq / distance**2
                elif n <= _Y:
                    move = dx if n == _X else dy
                    change = change - rate * 2.*move * z**2 / distance**2
            rows.append(2.*(np.conj(1. + scattered) * change).real)
        return hologram, np.array(rows)

    def fit(self,
            start: NDArray,
            free: list[int],
            steps: int = 25) -> tuple[float, NDArray]:
        '''Levenberg-Marquardt: the sum of squares and the parameters.'''
        p, indexes = np.clip(start, _LOWER, _UPPER), np.array(free)
        scale = _SCALE[indexes]
        damping = 1e-2
        hologram, rows = self.evaluate(p, indexes)
        rest = self.data - hologram
        cost = float(rest @ rest)
        for _ in range(steps):
            rows = rows * scale[:, None]
            curvature, slope = rows @ rows.T, rows @ rest
            diagonal = np.diag(curvature)
            diagonal = np.diag(diagonal + 1e-12 * diagonal.max() + 1e-300)
            for _ in range(6):
                step = np.linalg.solve(curvature + damping * diagonal, slope)
                trial = p.copy()
                trial[indexes] += scale * step
                trial = np.clip(trial, _LOWER, _UPPER)
                if trial[_Z] * p[_Z] > 0.:      # it stays on its side
                    rest = self.data - self.evaluate(trial)[0]
                    if rest @ rest < cost:
                        break
                damping *= 5.
            else:
                break
            gain, p = 1. - float(rest @ rest) / cost, trial
            cost, damping = float(rest @ rest), max(damping / 8., 1e-6)
            if gain < 1e-4:
                break
            rows = self.evaluate(p, indexes)[1]
        return cost, p


@dataclass
class FastCapsuleEstimator:
    '''Fits the pose, size and index of a rod-like cell in a fraction of 1 s.

    :class:`~pylorenzmie.reconstruction.RayleighSommerfeld` gives the side of
    the focal plane, the height and the azimuth.  The fit that starts there
    takes the cell for a weak scatterer (the approximation of Rayleigh and
    Gans, with two more orders of the delay in the cell), whose hologram takes
    a Fourier transform and no T-matrix.

    Parameters
    ----------
    instrument : Instrument
        Wavelength, pixel size, index of the medium and polarization.
    spherical : float, optional
        Spherical aberration, if it is known; it belongs to the microscope.
        Default: None, to fit it.
    shape : dict, optional
        ``a_p`` [μm], ``l_p`` [μm] and ``n_p`` of a cell whose shape is known,
        to fit its pose only.  Default: None.
    radius : float, optional
        Radius of the region that is fitted [μm].  Default: None, for 0.55
        times the height, and from 9 to 15: only light at large angles shows
        the radius of the cell.

    Notes
    -----
    The approximation needs a phase delay across the cell,
    :math:`4 \\pi a_p (n_p - n_m) / \\lambda`, below about 0.6, as bacteria in
    water have.  :class:`~pylorenzmie.analysis.CapsuleEstimator` has no such
    limit, and takes many times longer.
    '''

    instrument: Instrument = field(default_factory=Instrument)
    spherical: float | None = None
    shape: dict[str, float] | None = None
    radius: float | None = None

    typical: ClassVar[dict[str, float]] = {'a_p': 0.46, 'l_p': 1.6, 'dn': 0.04}

    def estimate(self,
                 image: NDArray,
                 center: tuple[float, float]) -> pd.Series:
        '''Fits the cell at a place in a normalized hologram.

        Parameters
        ----------
        image : numpy.ndarray
            Normalized hologram; pixels that are not finite are left out.
        center : tuple of float
            Position (x, y) of the cell, to about 1 μm [pixels].

        Returns
        -------
        result : pandas.Series
            The parameters of a ``Spherocylinder`` and ``spherical``, in the
            units of the models (``x_p``, ``y_p``, ``z_p`` in pixels);
            ``residual``, the root-mean-square difference from the hologram;
            ``unexplained``, its square relative to that of the hologram
            minus 1; and ``dchi2``, how much worse the opposite tilt fits, in
            units of the variance of the residual.  A small ``dchi2`` means
            that the sign of the tilt is not known.

        Raises
        ------
        ValueError
            If the cell is outside of the image, or too few pixels are usable.
        '''
        optics = RayleighSommerfeld(self.instrument)
        region = optics.region(image, center)
        if np.count_nonzero(region.usable) < 100:
            raise ValueError('too few usable pixels around the cell')
        place = optics.locate(region)
        height = abs(place.z_p) * self.instrument.magnification
        optics.radius = (float(np.clip(0.55 * height, 9., 15.))
                         if self.radius is None else self.radius)
        region = optics.region(image, center)
        model = _Model(optics, region)
        size, n_m = self.instrument.magnification, self.instrument.n_m
        shape = self.shape
        start = np.zeros(9)
        start[[_X, _Y]] = [(center[0] - region.center[0]) * size,
                           (center[1] - region.center[1]) * size]
        start[_PHI] = place.phi
        start[[_A, _L, _N]] = (list(self.typical.values()) if shape is None
                               else [shape['a_p'],
                                     shape['l_p'],
                                     shape['n_p'] - n_m])
        free = [_X, _Y, _Z, _THETA, _PHI]
        if shape is None:
            free += [_A, _L, _N]
        if self.spherical is None:
            free += [_SPHERICAL]
        fits = []
        for z, spherical in self._scan(model, start, place.z_p * size):
            for theta in (-0.4, 0.4):
                guess = start.copy()
                guess[[_Z, _THETA, _SPHERICAL]] = z, theta, spherical
                fits.append(model.fit(guess, free, steps=8))
        cost, p = model.fit(min(fits, key=lambda fit: fit[0])[1], free)
        mirror = p.copy()
        mirror[_THETA] *= -1.
        free.remove(_THETA)
        other = model.fit(mirror, free)[0]
        if other < cost:                # the first fit had stopped too early
            free.append(_THETA)
            cost, p = model.fit(mirror, free)
            other = cost
        return self._result(model, region, p, cost, other)

    def _scan(self,
              model: _Model,
              start: NDArray,
              height: float) -> list[tuple[float, float]]:
        '''Heights and aberrations from which to start [μm, wavelengths].

        Both move the focus, so the height that was found is that of a line of
        pairs.  A typical cell shows which of them make such fringes.
        '''
        heights = height + np.arange(-6., 6.1, 0.5)
        heights = heights[heights * height > 0.]
        values = (np.arange(-3., 3.1, 0.5) if self.spherical is None
                  else np.array([self.spherical]))
        x, y, _, a, length, dn, theta, phi, _ = start
        wave = (model.factor * dn
                * model.shape(a, length, dn, theta, phi)[0]
                * np.exp(-1j * (x * model.q[0] + y * model.q[1])))
        spectra = [wave * model.landing(z) * np.exp(-1j * z * model.q[2])
                   for z in heights]
        fields = model.transform(np.array(spectra))
        rsq = (model.x - x)**2 + (model.y - y)**2
        scores = []
        for z, scattered in zip(heights, fields, strict=True):
            phase = 1j * model.seidel * (rsq / (rsq + z**2))**2
            for value in values:
                fringes = (scattered * np.exp(value * phase)).real
                match = float(fringes @ model.data)
                scores.append((match * abs(match) / (fringes @ fringes),
                               float(z),
                               float(value)))
        scores.sort(reverse=True)
        _, z, value = scores[0]
        starts = [(z, value)]
        for _, z, other in scores:
            if abs(other - value) > 0.9:
                starts.append((z, other))
                break
        return starts

    def _result(self,
                model: _Model,
                region: Region,
                p: NDArray,
                cost: float,
                other: float) -> pd.Series:
        size = self.instrument.magnification
        theta, phi = canonical(p[_THETA], p[_PHI])
        values = p.copy()
        values[_X] = region.center[0] + p[_X] / size
        values[_Y] = region.center[1] + p[_Y] / size
        values[_Z] = p[_Z] / size
        values[_N] += self.instrument.n_m
        values[_THETA], values[_PHI] = theta, phi
        npix = len(model.data)
        result = pd.Series(dict(zip(_NAMES, values.tolist(), strict=True)))
        result['residual'] = np.sqrt(cost / npix)
        result['unexplained'] = cost / float(model.data @ model.data)
        result['dchi2'] = (other / cost - 1.) * npix
        return result
