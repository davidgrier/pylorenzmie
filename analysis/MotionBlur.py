'''Motion of a particle from the blurring of its hologram.

A particle that moves while the shutter of the camera is open leaves a
blurred hologram: the rings lose contrast where they cross the direction of
motion, and keep it along the sides.  Dixon, Cheong and Grier introduced the
measurement of velocity from this difference.  :class:`MotionBlur` builds on
their work: it fits the displacement during the exposure, on a scale that
follows from the optics and the height of the particle, and does not need the
size or the refractive index of the particle.  The guide,
:doc:`/motionblur`, compares the methods.

The measurement of one hologram, :meth:`MotionBlur.measure`, serves four
purposes:

- to detect the motion of one particle (:meth:`MotionBlur.measure`);
- to detect a motion that the particles of an image share
  (:meth:`MotionBlur.analyze` and :meth:`MotionBlur.combine`);
- to estimate velocities when the exposure time is known
  (:meth:`MotionBlur.velocity`);
- to estimate the exposure time when the velocities are known, from tracking
  (:meth:`MotionBlur.exposure`).

.. warning::

   This module is a prototype.  It has been tested with simulated holograms,
   and not yet with recorded ones whose exposure time is known.

References
----------
L. Dixon, F. C. Cheong and D. G. Grier, "Holographic particle-streak
velocimetry," *Optics Express* **19**, 4393-4398 (2011).
`doi:10.1364/OE.19.004393 <https://doi.org/10.1364/OE.19.004393>`__
'''

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.linalg import solveh_banded
from scipy.spatial import KDTree
from scipy.stats import norm

from pylorenzmie.lib.lmtypes import Image
from pylorenzmie.theory.Instrument import Instrument

#: Iterations of the fit of one hologram.
_ITERATIONS = 10
#: Pixels nearer to the center than this are not used.
_INNERMOST = 5.
#: Fewest rings that are worth a fit.
_FEWEST = 2.
#: Holograms that differ from the others by more than this many standard
#: errors count less.
_OUTLIER = 2.
#: Samples of the particles for the uncertainty of the exposure time.
_SAMPLES = 200
#: One-sided 95% of a normal distribution.
_CONFIDENCE = 1.645
#: What :meth:`MotionBlur.measure` returns.
_COLUMNS = ['x_p', 'y_p', 'blur_c', 'blur_s', 'dblur', 'displacement',
            'direction', 'pvalue', 'radius']


def blurred(image: Image, dx: float, dy: float) -> Image:
    '''Image of something that moves steadily during the exposure.

    Parameters
    ----------
    image : numpy.ndarray
        Image without motion, shape ``(ny, nx)``.
    dx, dy : float
        Displacement during the exposure [pixels].

    Returns
    -------
    blurred : numpy.ndarray
        Average of the image over the displacement, which is centered on the
        position in ``image``.

    Notes
    -----
    The image is continued beyond its edges by its outermost pixels, so
    pixels within half of the displacement of an edge are not accurate.
    '''
    pad = int(np.ceil(np.hypot(dx, dy))) + 1
    padded = np.pad(np.asarray(image, float), pad, mode='edge')
    ny, nx = padded.shape
    kx, ky = np.fft.rfftfreq(nx), np.fft.fftfreq(ny)[:, None]
    transform = np.fft.rfft2(padded) * np.sinc(kx * dx + ky * dy)
    average = np.fft.irfft2(transform, padded.shape)
    return average[pad:-pad, pad:-pad]


@dataclass
class Exposure:
    '''What :meth:`MotionBlur.exposure` finds.

    Attributes
    ----------
    time : float
        Exposure time [s], or 0 if the blur does not increase with the speed.
    limit : float
        Upper limit of the exposure time, at 95% confidence [s].
    pvalue : float
        How likely it is that the blur would seem to increase with the speed
        as much as it does, if it did not.  The time is measured if this is
        small; otherwise only the limit has a meaning.
    background : tuple[float, float]
        Part of ``blur_c`` and ``blur_s`` that does not depend on the
        velocity, and therefore is not motion [pixels²].  It belongs in
        :attr:`MotionBlur.background`.
    count : int
        Number of holograms.
    '''

    time: float
    limit: float
    pvalue: float
    background: tuple[float, float]
    count: int


@dataclass
class MotionBlur:
    '''Measures the blurring of holograms by motion in the image plane.

    Parameters
    ----------
    instrument : Instrument
        Wavelength, pixel size and index of the medium.
    rings : float, optional
        Number of rings of a hologram to use.  More rings are more sensitive,
        and more likely to overlap the rings of a neighbor.  Default: 8.
    isolation : float, optional
        A particle is isolated if its nearest neighbor is farther than this
        number of times the radius of its rings.  Default: 1.35.
    background : tuple[float, float], optional
        ``blur_c`` and ``blur_s`` of a particle that does not move [pixels²].
        Something other than motion can weaken the rings in one direction,
        and looks like motion.  :meth:`exposure` measures it.
        Default: ``(0., 0.)``.

    Notes
    -----
    An average over a straight displacement :math:`L` in the direction
    :math:`\\phi` multiplies the contrast of fringes with the wavenumber
    :math:`q` by :math:`\\mathrm{sinc}(q L \\cos(\\theta - \\phi)/2)`, where
    :math:`\\theta` is the direction in which the fringes follow each other.
    For the rings of a particle at the height :math:`z_p`, this is the polar
    angle, and

    .. math::

        q(r) = \\frac{k r}{\\sqrt{r^2 + z_p^2}},

    where :math:`k` is the wavenumber in the medium.  The fit of a hologram
    has the displacement, the center and a slight ellipticity as its
    parameters, together with the profile of the rings, which is free.

    The displacement is reported as :math:`L^2 \\cos 2\\phi` (``blur_c``) and
    :math:`L^2 \\sin 2\\phi` (``blur_s``), because a small displacement
    :math:`L` changes the hologram in proportion to :math:`L^2`.  These have
    errors that average to zero, so they can be averaged and fitted, and
    :math:`L` cannot: noise alone gives a displacement that is not zero.

    A direction and its opposite blur a hologram in the same way, so the
    direction is known up to half a turn.  Motion along the axis weakens the
    rings equally in all directions and is not measured.

    The displacement must be smaller than the spacing of the outermost rings
    that are used, :math:`2 \\pi / q`.  Beyond that the contrast vanishes and
    returns, and the result is too large.  Fewer :attr:`rings` extend the
    range.

    A particle that does not move has a small ``blur_c`` and ``blur_s``,
    because the light that it scatters is weaker along the polarization of
    the illumination.  For a sphere of polystyrene with a diameter of 1 μm in
    water, this looks like a displacement of about a third of the wavelength
    in the medium.  An object that is not a sphere, such as a pair of spheres
    that stick together, can look strongly blurred.
    '''

    instrument: Instrument = field(default_factory=Instrument)
    rings: float = 8.
    isolation: float = 1.35
    background: tuple[float, float] = (0., 0.)

    def radius(self, z_p: float, rings: float | None = None) -> float:
        '''Radius of the hologram that is used.

        Parameters
        ----------
        z_p : float
            Height of the particle [pixels].
        rings : float, optional
            Number of rings.  Default: None, for :attr:`rings`.

        Returns
        -------
        radius : float
            Radius [pixels] at which the scattered wave is ``rings``
            wavelengths behind that at the center.
        '''
        rings = self.rings if rings is None else rings
        path = 2. * np.pi * rings / self.instrument.wavenumber()
        return float(np.sqrt(path * (path + 2. * abs(z_p))))

    def measure(self,
                image: Image,
                x_p: float,
                y_p: float,
                z_p: float) -> pd.Series:
        '''Measures the blurring of the hologram of one particle.

        Parameters
        ----------
        image : numpy.ndarray
            Normalized hologram, with a background of 1.  Pixels that are
            not finite are left out.
        x_p, y_p : float
            Center of the particle [pixels], to within a few pixels.
        z_p : float
            Height of the particle [pixels].

        Returns
        -------
        blur : pandas.Series
            ``x_p`` and ``y_p``, the center from this fit [pixels];
            ``blur_c`` and ``blur_s``, the measured blurring less
            :attr:`background`, and ``dblur``, the uncertainty of each
            [pixels²]; ``displacement`` during the exposure [pixels] and its
            ``direction``, from the +x axis toward the +y axis, from 0 to pi
            [rad]; ``pvalue``, how likely it is that noise alone looks as
            blurred as this; and ``radius``, the radius of what was used
            [pixels].  All but the center are ``nan`` if fewer than half of
            the rings that are asked for are inside the image, or if the fit
            fails.
        '''
        ny, nx = np.shape(image)
        wanted = self.radius(z_p)
        radius = min(wanted, x_p - 1., y_p - 1., nx - 2. - x_p, ny - 2. - y_p)
        fewest = self.radius(z_p, max(self.rings / 2., _FEWEST))
        failed = pd.Series([x_p, y_p] + [np.nan] * 7, index=_COLUMNS)
        if radius < fewest:
            return failed
        fit = self._fit(image, x_p, y_p, z_p, radius)
        if fit is None:
            return failed
        x, y, c, s, error = fit
        return pd.Series(
            [x, y, *self._summary(c - self.background[0],
                                  s - self.background[1],
                                  error), radius],
            index=_COLUMNS)

    def analyze(self, image: Image, particles: pd.DataFrame) -> pd.DataFrame:
        '''Measures the blurring of every hologram in an image.

        Parameters
        ----------
        image : numpy.ndarray
            Normalized image, with a background of 1.
        particles : pandas.DataFrame
            ``x_p``, ``y_p`` and ``z_p`` [pixels] of all of its particles.

        Returns
        -------
        particles : pandas.DataFrame
            A copy of ``particles`` with the results of :meth:`measure`, and
            ``isolated``, which is False if the rings of the particle
            overlap those of a neighbor so much that its blurring is not to
            be trusted.  ``x_p`` and ``y_p`` stay as they are.
        '''
        table = particles.copy()
        xy = table[['x_p', 'y_p']].to_numpy(float).reshape(-1, 2)
        z = table['z_p'].to_numpy(float)
        columns = _COLUMNS[2:]
        blur = np.array([self.measure(image, x, y, height)[columns]
                         for (x, y), height in zip(xy, z, strict=True)],
                        dtype=float).reshape(-1, len(columns))
        for name, values in zip(columns, blur.T, strict=True):
            table[name] = values
        nearest = (KDTree(xy).query(xy, k=2)[0][:, 1] if len(xy) > 1
                   else np.full(len(xy), np.inf))
        table['isolated'] = nearest > self.isolation * np.array(
            [self.radius(height) for height in z])
        return table

    def combine(self, blurs: pd.DataFrame) -> pd.Series:
        '''Blurring that several holograms have in common.

        Holograms that are too noisy one by one can show together that the
        particles move, if they move in the same direction.

        Parameters
        ----------
        blurs : pandas.DataFrame
            Results of :meth:`analyze`, for one image or several.  Particles
            that are not isolated are left out.

        Returns
        -------
        blur : pandas.Series
            ``blur_c``, ``blur_s``, ``dblur``, ``displacement``,
            ``direction`` and ``pvalue`` as in :meth:`measure`, for the
            weighted mean, and ``count``, the number of holograms.  The
            displacement is about the root-mean-square if the speeds differ.
            Holograms that disagree with most of the others count less, and
            ``dblur`` includes the scatter.
        '''
        good = self._usable(blurs)
        names = _COLUMNS[2:-1]
        if len(good) == 0:
            return pd.Series([np.nan] * len(names) + [0],
                             index=[*names, 'count'])
        data = good[['blur_c', 'blur_s']].to_numpy(float)
        error = _errors(data, good['dblur'].to_numpy(float))
        mean = np.median(data, axis=0)
        weight = error ** -2
        for _ in range(20):
            distance = np.hypot(*(data - mean).T) / error
            weight = error ** -2 * np.minimum(
                1., _OUTLIER / np.maximum(distance, _OUTLIER))
            mean = np.average(data, axis=0, weights=weight)
        return pd.Series([*self._summary(float(mean[0]),
                                         float(mean[1]),
                                         float(weight.sum() ** -0.5)),
                          len(good)], index=[*names, 'count'])

    def velocity(self,
                 blurs: pd.DataFrame | pd.Series,
                 exposure: float) -> pd.DataFrame | pd.Series:
        '''Velocities from the blurring and the exposure time.

        Parameters
        ----------
        blurs : pandas.DataFrame or pandas.Series
            Results of :meth:`measure`, :meth:`analyze` or :meth:`combine`.
        exposure : float
            Exposure time [s].

        Returns
        -------
        velocities : pandas.DataFrame or pandas.Series
            A copy of ``blurs`` with the ``speed`` and its uncertainty
            ``dspeed`` [μm/s].  The sense of the ``direction`` is not known.
            The speed is too large on average where the blurring is not
            significant (``pvalue``).

        Raises
        ------
        ValueError
            If the exposure time is not positive.
        '''
        if not exposure > 0.:
            raise ValueError(f'the exposure time must be positive: {exposure}')
        scale = self.instrument.magnification / exposure
        table = blurs.copy()
        table['speed'] = scale * blurs['displacement']
        table['dspeed'] = (scale * blurs['dblur']
                           / (2. * blurs['displacement']))
        return table

    def exposure(self,
                 blurs: pd.DataFrame,
                 seed: int = 0) -> Exposure:
        '''Exposure time from the blurring of particles of known velocity.

        Blurring by motion grows as the square of the speed.  What does not
        depend on the velocity is not motion, and is measured separately, if
        the speeds differ enough.

        Parameters
        ----------
        blurs : pandas.DataFrame
            Results of :meth:`analyze`, for as many images as possible, with
            the velocity of each particle from tracking, ``v_x`` and ``v_y``
            [μm/s].  A column ``particle`` tells which holograms belong to
            the same particle: their errors are not independent.  Particles
            that are not isolated are left out.
        seed : int, optional
            Of the random samples that give the uncertainty.  Default: 0.

        Returns
        -------
        exposure : Exposure
            The time, its upper limit, and the background.

        Raises
        ------
        ValueError
            If there are fewer than three particles that can be used.
        '''
        good = self._usable(blurs)
        good = good.loc[np.isfinite(good['v_x']) & np.isfinite(good['v_y'])]
        labels = (good['particle'] if 'particle' in good
                  else pd.Series(np.arange(len(good)), index=good.index))
        groups = list(good.groupby(labels.to_numpy()).indices.values())
        if len(groups) < 3:
            raise ValueError(f'{len(groups)} particles do not give an '
                             'exposure time')
        v_x, v_y = (good[name].to_numpy(float)
                    / self.instrument.magnification for name in ('v_x', 'v_y'))
        # the background that has been subtracted already is not lost
        data = np.column_stack([good['blur_c'], good['blur_s']])
        data = data.astype(float) + np.asarray(self.background)
        motion = np.column_stack([v_x ** 2 - v_y ** 2, 2. * v_x * v_y])
        error = _errors(data, good['dblur'].to_numpy(float))
        best = _regress(motion, data, error)
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(_SAMPLES):
            chosen = rng.integers(len(groups), size=len(groups))
            rows = np.concatenate([groups[k] for k in chosen])
            samples.append(_regress(motion[rows], data[rows], error[rows])[0])
        spread = float(np.std(samples))
        square = max(float(best[0]), 0.)
        return Exposure(
            time=float(np.sqrt(square)),
            limit=float(np.sqrt(square + _CONFIDENCE * spread)),
            pvalue=float(norm.sf(best[0] / spread)) if spread else 0.,
            background=(float(best[1]), float(best[2])),
            count=len(good))

    @staticmethod
    def _summary(c: float, s: float, error: float) -> list[float]:
        '''``blur_c``, ``blur_s``, ``dblur`` and what follows from them.'''
        square = np.hypot(c, s)
        return [c, s, error, float(np.sqrt(square)),
                float(np.arctan2(s, c) / 2. % np.pi),
                float(np.exp(-0.5 * (square / error) ** 2))]

    @staticmethod
    def _usable(blurs: pd.DataFrame) -> pd.DataFrame:
        '''The isolated particles that have a measurement.'''
        good = np.isfinite(blurs['dblur'].to_numpy(float))
        if 'isolated' in blurs:
            good &= blurs['isolated'].to_numpy(bool)
        return blurs.loc[good]

    def _fit(self,
             image: Image,
             x_p: float,
             y_p: float,
             z_p: float,
             radius: float) -> tuple[float, ...] | None:
        '''Center, blurring and its uncertainty, by the method of Gauss and
        Newton.

        The model is ``profile(rho) * sinc(...)`` at every pixel.  The
        profile is linear between knots one pixel apart, and is solved for in
        each iteration.
        '''
        k = self.instrument.wavenumber()
        reach = int(np.ceil(radius)) + 2
        left, top = max(int(x_p) - reach, 0), max(int(y_p) - reach, 0)
        crop = np.asarray(image[top:int(y_p) + reach + 2,
                                left:int(x_p) + reach + 2], float) - 1.
        rows, columns = np.nonzero(np.isfinite(crop))
        data = crop[rows, columns]
        px, py = columns + float(left), rows + float(top)
        # center, ellipticity, and blurring in units of 10 pixels^2
        p = np.array([x_p, y_p, 0., 0., 0., 0.])
        covariance, noise = np.zeros((6, 6)), 0.
        for _ in range(_ITERATIONS):
            dx, dy = px - p[0], py - p[1]
            r = np.hypot(dx, dy)
            keep = (r > _INNERMOST) & (r < radius)
            if np.count_nonzero(keep) < radius ** 2:
                return None             # a third of the pixels, or fewer
            r, b = r[keep], data[keep]
            cos, sin = dx[keep] / r, dy[keep] / r
            cos2, sin2 = cos * cos - sin * sin, 2. * sin * cos
            rho = r * (1. + p[2] * cos2 + p[3] * sin2)
            q = k * r / np.hypot(r, z_p)
            c, s = 10. * p[4:]
            length, angle = np.sqrt(np.hypot(c, s)), np.arctan2(s, c) / 2.
            contrast = np.sinc(q * length / (2. * np.pi)
                               * (cos * np.cos(angle) + sin * np.sin(angle)))
            value, slope = _profile(rho, b, contrast)
            residual = b - value * contrast
            slope = slope * contrast
            loss = -10. * value * q * q / 48.
            jacobian = np.stack([-slope * cos, -slope * sin,
                                 slope * r * cos2, slope * r * sin2,
                                 loss * cos2, loss * sin2])
            matrix = jacobian @ jacobian.T
            try:
                covariance = np.linalg.inv(matrix)
            except np.linalg.LinAlgError:
                return None
            step = covariance @ (jacobian @ residual)
            step[:2] = np.clip(step[:2], -2., 2.)
            p = p + step
            noise = float(np.mean(residual ** 2))
            if not np.hypot(p[0] - x_p, p[1] - y_p) < 10.:
                return None
            if np.abs(step).max() < 1e-4:
                break
        if not np.isfinite(p).all():
            return None
        error = 10. * np.sqrt(noise * covariance[[4, 5], [4, 5]].mean())
        return p[0], p[1], 10. * p[4], 10. * p[5], float(error)


def _profile(rho: NDArray[np.floating],
             data: NDArray[np.floating],
             contrast: NDArray[np.floating]
             ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    '''The best ``f`` in ``data = f(rho) * contrast``, and its slope.

    ``f`` is linear between knots at the whole numbers.
    '''
    low = rho.astype(int)
    part = rho - low
    count = int(low.max()) + 2
    square = contrast * contrast

    def total(index: NDArray, values: NDArray) -> NDArray:
        return np.bincount(index, values, count)

    diagonal = (total(low, square * (1. - part) ** 2)
                + total(low + 1, square * part ** 2))
    beside = total(low, square * part * (1. - part))
    right = (total(low, data * contrast * (1. - part))
             + total(low + 1, data * contrast * part))
    # a little on the diagonal, for the knots that no pixel touches
    bands = np.stack([np.roll(beside, 1),
                      diagonal + 1e-6 * diagonal.max()])
    knots = solveh_banded(bands, right)
    slope = np.gradient(knots)
    return (knots[low] * (1. - part) + knots[low + 1] * part,
            slope[low] * (1. - part) + slope[low + 1] * part)


def _errors(data: NDArray[np.floating],
            error: NDArray[np.floating]) -> NDArray[np.floating]:
    '''The errors of measurements, with what else scatters them.

    The scatter is the median absolute deviation, which outliers hardly
    change.
    '''
    deviation = np.median(np.abs(data - np.median(data, axis=0)), axis=0)
    scatter = np.mean((1.4826 * deviation) ** 2)
    excess = max(float(scatter - np.median(error ** 2)), 0.)
    return np.sqrt(error ** 2 + excess)


def _regress(motion: NDArray[np.floating],
             data: NDArray[np.floating],
             error: NDArray[np.floating]) -> NDArray[np.floating]:
    '''Square of the exposure time and the two parts of the background.

    A fit of ``data = square * motion + background``, in which outliers
    count less (Huber's loss, with the scatter as the scale).
    '''
    size = len(data)
    design = np.zeros((2 * size, 3))
    design[:, 0] = motion.T.ravel()
    design[:size, 1] = 1.
    design[size:, 2] = 1.
    values, base = data.T.ravel(), np.tile(1. / error, 2)
    scales = np.abs(design).max(axis=0)
    scales[scales == 0.] = 1.
    weight = np.ones(2 * size)
    best = np.zeros(3)
    for _ in range(20):
        w = base * np.sqrt(weight)
        scaled = design / scales * w[:, None]
        best = np.linalg.lstsq(scaled, values * w, rcond=None)[0] / scales
        residual = np.abs(values - design @ best) * base
        scale = 1.345 * 1.4826 * np.median(residual) + 1e-12
        weight = np.minimum(1., scale / np.maximum(residual, 1e-12))
    return best
