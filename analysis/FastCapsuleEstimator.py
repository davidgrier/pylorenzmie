'''A fast fit of the hologram of a rod-like cell, for light it scatters weakly.
'''

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.fft import ifft2
from scipy.ndimage import gaussian_filter
from scipy.special import j0, j1

from pylorenzmie.reconstruction import RayleighSommerfeld, Region
from pylorenzmie.theory.Instrument import Instrument
from pylorenzmie.theory.Spherocylinder import canonical

try:
    from pylorenzmie.analysis import _capsuleform
except ImportError:                     # Numba is an optional extra
    _compiled: Any = None
else:
    _compiled = _capsuleform

_NAMES = ('x_p', 'y_p', 'z_p', 'a_p', 'l_p', 'n_p', 'theta', 'phi',
          'spherical')
_POSE = ('x_p', 'y_p', 'z_p', 'theta', 'phi')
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


def _flipped(p: NDArray) -> NDArray:
    '''The parameters with the opposite tilt.'''
    return np.where(np.arange(len(p)) == _THETA, -p, p)


def _inside(image: NDArray, place: NDArray) -> bool:
    '''Whether a place (x, y) is in the image.'''
    return bool(0. <= place[0] <= image.shape[1] - 1
                and 0. <= place[1] <= image.shape[0] - 1)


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

    def forms(self,
              p: NDArray,
              q: NDArray,
              qsq: NDArray,
              slopes: bool) -> dict[int, NDArray]:
        '''Transform of the capsule, and its derivatives by the parameters.

        The transform has the key -1, and a derivative the index of its
        parameter.  That by ``n_p`` leaves out the contrast of the cell.
        '''
        a, length, dn, theta, phi = p[_A:_SPHERICAL]
        rate = self.k / self.n_m
        if _compiled is not None:
            table = _compiled.capsule_form(q,
                                           qsq,
                                           a,
                                           length,
                                           rate * dn,
                                           theta,
                                           phi,
                                           _NODES,
                                           _WEIGHTS,
                                           _compiled.TABLES,
                                           slopes)
            if not slopes:
                return {-1: table[0]}
            return {-1: table[0], _A: table[1], _L: table[2],
                    _N: rate * table[3], _THETA: table[4], _PHI: table[5]}
        form, slope = self.shape(q, qsq, a, length, dn, theta, phi)
        forms = {-1: form, _N: rate * slope}
        for n in (_A, _L, _THETA, _PHI) if slopes else ():
            moved = p.copy()
            moved[n] += _STEP
            other = self.shape(q, qsq, *moved[_A:_SPHERICAL])[0]
            forms[n] = (other - form) / _STEP
        return forms

    def shape(self,
              q: NDArray,
              qsq: NDArray,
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
        qx, qy, qz = q
        along = (np.cos(theta) * (np.cos(phi) * qx + np.sin(phi) * qy)
                 + np.sin(theta) * qz)
        across = np.sqrt(np.maximum(qsq - along**2, 1e-6))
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

    def transform(self,
                  spectra: NDArray,
                  lit: NDArray | slice = slice(None)) -> NDArray:
        '''Fields at the usable pixels, from the wavevectors that are lit.'''
        padded = np.zeros((len(spectra), self.n**2), dtype=complex)
        padded[:, self.inside[lit]] = spectra
        fields = np.asarray(ifft2(padded.reshape(-1, self.n, self.n)))
        return fields.reshape(len(spectra), -1)[:, self.pixels]

    def evaluate(self,
                 p: NDArray,
                 free: NDArray | None = None) -> tuple[NDArray, NDArray]:
        '''The hologram minus 1, and its derivatives by the free parameters.'''
        x, y, z, _, _, dn, _, _, spherical = p
        m = 1. + dn / self.n_m
        landing = self.landing(z)
        lit = np.flatnonzero(landing)
        q = self.q[:, lit]
        wave = (self.factor[lit] * landing[lit] * (m**2 - 1.)
                * np.exp(-1j * (np.array([x, y, z]) @ q)))
        forms = self.forms(p, q, self.qsq[lit], free is not None)
        spectra = [wave * forms[-1]]
        for n in () if free is None else free:
            if n <= _Z:
                spectra.append(-1j * q[n] * spectra[0])
            elif n == _N:
                contrast = 2.*m / (m**2 - 1.) / self.n_m
                spectra.append(spectra[0] * contrast + wave * forms[n])
            elif n != _SPHERICAL:
                spectra.append(wave * forms[n])
        fields = self.transform(np.array(spectra), lit)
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
            steps: int = 25,
            check: Callable[[], None] | None = None
            ) -> tuple[float, NDArray]:
        '''Levenberg-Marquardt: the sum of squares and the parameters.'''
        p, indexes = np.clip(start, _LOWER, _UPPER), np.array(free)
        scale = _SCALE[indexes]
        damping = 1e-2
        hologram, rows = self.evaluate(p, indexes)
        rest = self.data - hologram
        cost = float(rest @ rest)
        for _ in range(steps):
            if check is not None:
                check()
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
        Those of ``a_p`` [μm], ``l_p`` [μm] and ``n_p`` that are known, and
        are not fitted.  Default: None.
    radius : float, optional
        Radius of the region that is fitted [μm].  Default: None, for 0.55
        times the height, and from 9 to 15: only light at large angles shows
        the radius of the cell.
    check : callable, optional
        Called often: it can raise an exception to stop.  Default: none.

    Notes
    -----
    The approximation needs a phase delay across the cell,
    :math:`4 \\pi a_p (n_p - n_m) / \\lambda`, below about 0.6, as bacteria in
    water have.  :class:`~pylorenzmie.analysis.CapsuleEstimator` has no such
    limit, and takes many times longer.

    Numba, if it is installed, makes this two to three times faster.  A fit
    runs on one thread, so fit many cells in several processes.
    '''

    instrument: Instrument = field(default_factory=Instrument)
    spherical: float | None = None
    shape: Mapping[str, float] | None = None
    radius: float | None = None
    check: Callable[[], None] | None = None

    typical: ClassVar[dict[str, float]] = {'a_p': 0.46, 'l_p': 1.6}
    contrast: ClassVar[float] = 0.04        # of the index with the medium

    def estimate(self,
                 image: NDArray,
                 center: tuple[float, float],
                 near: Mapping[str, float] | None = None,
                 search: bool = True,
                 least: float = 0.) -> pd.Series:
        '''Fits the cell at a place in a normalized hologram.

        Parameters
        ----------
        image : numpy.ndarray
            Normalized hologram; pixels that are not finite are left out.
        center : tuple of float
            Position (x, y) of the cell, to about 1 μm [pixels].
        near : dict, optional
            ``z_p``, ``theta`` and ``phi`` from which to start too, such as
            those of the cell in the last image.  Default: None.
        search : bool, optional
            False to start from ``near`` alone, and its mirror image, which is
            faster.  It needs ``spherical`` to be known.  Default: True.
        least : float, optional
            The search gives up if a typical cell explains less than this
            fraction of the hologram: 0.1 tells cells from dust before the
            fits, which take most of the time.  Default: 0.

        Returns
        -------
        result : pandas.Series
            The parameters of a ``Spherocylinder`` and ``spherical``, in the
            units of the models (``x_p``, ``y_p``, ``z_p`` in pixels);
            ``residual``, the root-mean-square difference from the hologram;
            ``unexplained``, its square relative to that of the hologram
            minus 1; and ``dchi2``, how much worse the opposite tilt fits, in
            units of the variance of the residual.  A small ``dchi2`` means
            that the sign of the tilt is not known.  ``attrs['mirror']`` has
            the parameters of the fit with the opposite tilt, and
            ``attrs['covariance']`` a dict of dicts with the covariances of
            what was fitted, for noise that pixels do not share.

        Raises
        ------
        ValueError
            If the cell is outside of the image, too few pixels are usable,
            nothing there is like a cell (``least``), or there is nothing
            from which to start.
        '''
        if not search and (near is None or self.spherical is None):
            raise ValueError('a fit without a search needs near and spherical')
        optics = RayleighSommerfeld(self.instrument)
        region = optics.region(image, center)
        if np.count_nonzero(region.usable) < 100:
            raise ValueError('too few usable pixels around the cell')
        found = near if near is not None and not search else {
            str(name): float(value)
            for name, value in optics.locate(region).to_dict().items()}
        height = abs(found['z_p']) * self.instrument.magnification
        optics.radius = (float(np.clip(0.55 * height, 9., 15.))
                         if self.radius is None else self.radius)
        region = optics.region(image, center)
        model = _Model(optics, region)
        size, n_m = self.instrument.magnification, self.instrument.n_m
        shape = {**self.typical, 'n_p': n_m + self.contrast,
                 **(self.shape or {})}
        start = np.zeros(9)
        start[[_X, _Y]] = [(center[0] - region.center[0]) * size,
                           (center[1] - region.center[1]) * size]
        start[_PHI] = found['phi']
        start[[_A, _L, _N]] = shape['a_p'], shape['l_p'], shape['n_p'] - n_m
        free = [_X, _Y, _Z, _THETA, _PHI]
        known = self.shape or {}
        free += [n for n in (_A, _L, _N) if _NAMES[n] not in known]
        if self.spherical is None:
            free += [_SPHERICAL]
        guesses = []
        starts = (self._scan(model, start, found['z_p'] * size) if search
                  else [])
        if search and self._likeness(model, start, starts[0]) < least:
            raise ValueError('nothing there is like a cell')
        for z, spherical in starts:
            for theta in (-0.4, 0.4):
                guess = start.copy()
                guess[[_Z, _THETA, _SPHERICAL]] = z, theta, spherical
                guesses.append(guess)
        if near is not None:
            guess = guesses[0].copy() if guesses else start.copy()
            if self.spherical is not None:
                guess[_SPHERICAL] = self.spherical
            guess[[_Z, _THETA, _PHI]] = (near['z_p'] * size,
                                         near['theta'],
                                         near['phi'])
            guesses.append(guess)
        fits = [model.fit(guess, free, 8, self.check) for guess in guesses]
        cost, p = model.fit(min(fits, key=lambda fit: fit[0])[1],
                            free,
                            check=self.check)
        held = [n for n in free if n != _THETA]
        other, mirror = model.fit(_flipped(p), held, check=self.check)
        if other < cost:                # the first fit had stopped too early
            cost, p = model.fit(mirror, free, check=self.check)
            other, mirror = model.fit(_flipped(p), held, check=self.check)
        result = self._values(region, p)
        npix = len(model.data)
        result['residual'] = np.sqrt(cost / npix)
        result['unexplained'] = cost / float(model.data @ model.data)
        result['dchi2'] = (other / cost - 1.) * npix
        result.attrs['mirror'] = self._values(region, mirror).to_dict()
        rows = model.evaluate(p, np.array(free))[1]
        units = np.ones(len(p))
        units[[_X, _Y, _Z]] = 1. / size
        rows /= units[free, None]
        names = [_NAMES[n] for n in free]
        result.attrs['covariance'] = pd.DataFrame(
            np.linalg.pinv(rows @ rows.T, rcond=1e-14, hermitian=True)
            * cost / npix,
            index=names,
            columns=names).to_dict()
        return result

    def hologram(self,
                 values: Mapping[str, float],
                 shape: tuple[int, int]) -> NDArray[np.floating]:
        '''The hologram of a cell, in an image that is 1 far from it.

        Parameters
        ----------
        values : dict
            The parameters of the cell, and ``spherical``, as
            :meth:`estimate` gives them.
        shape : tuple of int
            Rows and columns of the image.

        Returns
        -------
        hologram : numpy.ndarray
        '''
        size = self.instrument.magnification
        height = abs(values['z_p']) * size
        optics = RayleighSommerfeld(self.instrument,
                                    radius=float(np.clip(height, 12., 25.)),
                                    spacing=size)
        image = np.ones(shape)
        region = optics.region(image, (values['x_p'], values['y_p']))
        p = np.array([float(values[name]) for name in _NAMES])
        p[_X] = (p[_X] - region.center[0]) * size
        p[_Y] = (p[_Y] - region.center[1]) * size
        p[_Z] *= size
        p[_N] -= self.instrument.n_m
        model = _Model(optics, region)
        rows, cols = (np.rint(axis / size + center).astype(int)
                      for axis, center in ((model.y, region.center[1]),
                                           (model.x, region.center[0])))
        image[rows, cols] += model.evaluate(p)[0]
        return image

    def follow(self,
               images: Iterable[NDArray],
               start: Mapping[str, float],
               reach: float = 3.5) -> Iterator[pd.Series]:
        '''Fits a cell in a sequence of images in which it moves.

        In each image after the first, the light is brought to a focus near
        the height that the cell had, and the cell is where that is brightest
        around the place that its last step leads to.

        Parameters
        ----------
        images : iterable of numpy.ndarray
            Normalized images, read one at a time.  Pixels that are not
            finite are left out.
        start : dict
            Pose in the first image: ``x_p``, ``y_p``, ``z_p``, ``theta`` and
            ``phi``.
        reach : float, optional
            How far the cell can be from where it is expected [μm].
            Default: 3.5.

        Yields
        ------
        result : pandas.Series
            As from :meth:`estimate`.  It ends when the cell leaves the image,
            or with the images.

        Raises
        ------
        ValueError
            If an image is blank around the cell.
        '''
        pose = {name: float(start[name]) for name in _POSE}
        center = np.array([pose['x_p'], pose['y_p']])
        step = np.zeros(2)
        for n, image in enumerate(images):
            place = center + step
            if n and _inside(image, place):
                place = self._find(image, place, pose['z_p'], reach)
            if not _inside(image, place):
                return
            result = self.estimate(image, (place[0], place[1]), pose)
            pose = {name: float(result.at[name]) for name in _POSE}
            found = np.array([pose['x_p'], pose['y_p']])
            if not _inside(image, found):
                return
            center, step = found, found - center
            yield result

    def _find(self,
              image: NDArray,
              place: NDArray,
              z_p: float,
              reach: float) -> NDArray:
        '''Where the refocused light is brightest around a place [pixels].'''
        optics = RayleighSommerfeld(self.instrument)
        region = optics.region(image, (place[0], place[1]))
        size = self.instrument.magnification
        heights = z_p * size + np.arange(-4., 4.1, 1.)
        heights = heights[heights * z_p > 0.]
        light = np.max(np.abs(optics.field(region, heights))**2, axis=0)
        light = gaussian_filter(light, 0.5 / region.spacing)
        dx, dy = ((region.axis + (c - p) * size)
                  for c, p in zip(region.center, place, strict=True))
        light[np.hypot(dx, dy[:, None]) > reach] = 0.
        if not np.max(light) > 1e-12:       # or not a number
            raise ValueError('the image is blank around the cell')
        row, col = np.unravel_index(int(np.argmax(light)), light.shape)
        return place + np.array([dx[col], dy[row]]) / size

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
        x, y, _, _, _, dn, _, _, _ = start
        wave = (model.factor * dn
                * model.forms(start, model.q, model.qsq, False)[-1]
                * np.exp(-1j * (x * model.q[0] + y * model.q[1])))
        spectra = [wave * model.landing(z) * np.exp(-1j * z * model.q[2])
                   for z in heights]
        fields = model.transform(np.array(spectra))
        rsq = (model.x - x)**2 + (model.y - y)**2
        scores = []
        for z, scattered in zip(heights, fields, strict=True):
            phase = 1j * model.seidel * (rsq / (rsq + z**2))**2
            wave = scattered * np.exp(values[0] * phase)
            step = np.exp(0.5 * phase)              # between the values
            for value in values:
                fringes = wave.real
                match = float(fringes @ model.data)
                scores.append((match * abs(match) / (fringes @ fringes),
                               float(z),
                               float(value)))
                wave = wave * step
        scores.sort(reverse=True)
        _, z, value = scores[0]
        starts = [(z, value)]
        for _, z, other in scores:
            if abs(other - value) > 0.9:
                starts.append((z, other))
                break
        return starts

    @staticmethod
    def _likeness(model: _Model,
                  start: NDArray,
                  best: tuple[float, float]) -> float:
        '''Fraction of the hologram that a typical cell explains.'''
        p = start.copy()
        p[[_Z, _SPHERICAL]] = best
        fringes = model.evaluate(p)[0]
        match = max(float(fringes @ model.data), 0.)
        return match**2 / float((fringes @ fringes)
                                * (model.data @ model.data))

    def _values(self, region: Region, p: NDArray) -> pd.Series:
        '''Parameters in the units of the models.'''
        size = self.instrument.magnification
        values = p.copy()
        values[_X] = region.center[0] + p[_X] / size
        values[_Y] = region.center[1] + p[_Y] / size
        values[_Z] = p[_Z] / size
        values[_N] += self.instrument.n_m
        values[[_THETA, _PHI]] = canonical(p[_THETA], p[_PHI])
        return pd.Series(dict(zip(_NAMES, values.tolist(), strict=True)))
