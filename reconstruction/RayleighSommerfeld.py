'''Rayleigh-Sommerfeld reconstruction and deconvolution of a hologram.

It takes no model of what scattered the light, and so serves for any sample
that scatters weakly: aggregates, cells, or several objects at once.
'''

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.fft import (fft2, fftfreq, ifft2, ifftshift, irfftn, next_fast_len,
                       rfftn)
from scipy.ndimage import gaussian_filter, maximum_filter

from pylorenzmie.theory.Instrument import Instrument


@dataclass
class Region:
    '''The part of a hologram to reconstruct, with pixels of its own.

    Attributes
    ----------
    data : numpy.ndarray
        The normalized hologram minus 1, a square; 0 where there is no
        measurement.
    usable : numpy.ndarray
        True for the pixels within the radius that were measured.
    axis : numpy.ndarray
        Coordinates of the columns, and of the rows, relative to the center
        [μm].
    center : tuple
        Position (x, y) of the center in the image [pixels].
    '''

    data: NDArray
    usable: NDArray
    axis: NDArray
    center: tuple[float, float]

    @property
    def spacing(self) -> float:
        '''Size of the pixels of the region [μm].'''
        return float(self.axis[1] - self.axis[0])


@dataclass
class RayleighSommerfeld:
    '''Reconstructs the light in a volume from a hologram.

    A normalized hologram minus 1 is about twice the real part of the
    scattered field in the focal plane.  The propagator takes that to other
    planes, and so to a volume, where the light comes to a focus on the objects
    that scattered it, whatever their shapes.  Their twin images, on the other
    side of the focal plane, are far out of focus.

    Parameters
    ----------
    instrument : Instrument
        Wavelength, pixel size, index of the medium and polarization.
    radius : float
        Radius of the region that is used [μm].  Default: 14.  A small one
        cuts off light at large angles, which lengthens the focus, and puts
        that of a high object too low, by 1 μm at 25 μm for a radius of 9.
    spacing : float
        Pixels smaller than this are resampled to it [μm]: a smaller value
        gives finer images and takes longer.  Default: 0.25.
    aperture : float
        Largest sine of the angle of the scattered light.  Default: 0.85.
    workers : int
        Number of threads for the Fourier transforms, or -1 for one on each
        processor: for a large volume, not if several are computed at once.
        Default: 1.

    Notes
    -----
    Heights are in μm here, positive above the focal plane, except for the
    ``z_p`` that :meth:`locate` returns, in pixels like every ``z_p``.

    References
    ----------
    L. Dixon, F. C. Cheong and D. G. Grier, "Holographic deconvolution
    microscopy for high-resolution particle tracking," Optics Express 19,
    16410-16417 (2011).

    C. Wang et al., "Holographic characterization of protein aggregates,"
    Journal of Pharmaceutical Sciences 105, 1074-1085 (2016), for images of
    irregular objects.
    '''

    instrument: Instrument = field(default_factory=Instrument)
    radius: float = 14.
    spacing: float = 0.25
    aperture: float = 0.85
    workers: int = 1

    @property
    def wavenumber(self) -> float:
        '''Wavenumber of the light in the medium [rad/μm].'''
        return 2.*np.pi * self.instrument.n_m / self.instrument.wavelength

    def region(self,
               image: NDArray,
               center: tuple[float, float]) -> Region:
        '''The region of a normalized hologram around a place.

        Parameters
        ----------
        image : numpy.ndarray
            Normalized hologram.  Pixels that are not finite are left out, and
            so is what lies beyond the edges.
        center : tuple of float
            Position (x, y) of the middle of the region [pixels].

        Returns
        -------
        region : Region

        Raises
        ------
        ValueError
            If no part of the region is in the image.
        '''
        size = self.instrument.magnification
        reach = int(np.ceil(1.25 * self.radius / size))
        n = int(next_fast_len(2*reach + 1))
        col, row = (int(round(c)) - n//2 for c in center)
        top, bottom = max(row, 0), min(row + n, image.shape[0])
        left, right = max(col, 0), min(col + n, image.shape[1])
        if top >= bottom or left >= right:
            raise ValueError('the center is too far outside of the image')
        data = np.full((n, n), np.nan)
        data[top - row:bottom - row, left - col:right - col] = \
            image[top:bottom, left:right] - 1.
        missing = ~np.isfinite(data)
        data[missing] = 0.
        # one bad pixel spoils every larger pixel that it is part of
        missing = maximum_filter(missing,
                                 int(np.ceil(self.spacing / size)))
        # fewer, larger pixels by leaving out the highest frequencies
        m = min(n, int(next_fast_len(int(np.ceil(n * size / self.spacing)))))
        keep = np.r_[:m - m//2, n - m//2:n]
        data = ifft2(fft2(data)[np.ix_(keep, keep)]).real * (m / n)**2
        index = np.arange(m) * n / m
        nearest = np.minimum(np.rint(index).astype(int), n - 1)
        x, y = ((index + corner - c) * size
                for corner, c in zip((col, row), center, strict=True))
        # one axis serves both: the center is moved by less than a pixel
        axis = (index - n//2) * size
        middle = (float(col + n//2), float(row + n//2))
        within = np.hypot(x, y[:, None]) < self.radius
        return Region(data,
                      within & ~missing[np.ix_(nearest, nearest)],
                      axis,
                      middle)

    def frequencies(self, region: Region) -> tuple[NDArray, NDArray, NDArray]:
        '''Wavevectors of the transform of a region.

        Parameters
        ----------
        region : Region

        Returns
        -------
        qx, qy : numpy.ndarray, shape (n, n)
            Components in the plane [rad/μm].
        kz : numpy.ndarray, shape (n, n)
            Component along the axis minus the wavenumber, and NaN beyond the
            aperture [rad/μm].
        '''
        q = 2.*np.pi * fftfreq(len(region.axis), region.spacing)
        qx, qy = np.meshgrid(q, q)
        k = self.wavenumber
        qsq = qx**2 + qy**2
        qsq[qsq >= (self.aperture * k)**2] = np.nan
        return qx, qy, np.sqrt(k**2 - qsq) - k

    def _spectrum(self, region: Region) -> NDArray:
        '''Transform of the region, faded to 0 at its radius.'''
        r = np.hypot(region.axis, region.axis[:, None]) / self.radius
        fade = 1. / (1. + np.exp((np.minimum(r, 2.) - 0.85) / 0.05))
        return fft2(region.data * fade)

    def field(self,
              region: Region,
              heights: NDArray) -> NDArray[np.complexfloating]:
        '''The scattered field at several heights.

        The phase of the incident wave is left out, so that a transparent
        object has a field near its focus that is imaginary.

        Parameters
        ----------
        region : Region
        heights : array_like
            Heights above the focal plane, negative below it [μm].

        Returns
        -------
        field : numpy.ndarray of complex, shape (len(heights), n, n)
        '''
        return self._propagate(self._spectrum(region), region, heights)

    def _propagate(self,
                   spectrum: NDArray,
                   region: Region,
                   heights: NDArray) -> NDArray:
        kz = self.frequencies(region)[2]
        z = np.atleast_1d(np.asarray(heights, dtype=float))
        wave = np.where(np.isfinite(kz), spectrum, 0.)
        kz = np.nan_to_num(kz)
        waves = np.empty((len(z), *wave.shape), dtype=complex)
        steps = np.diff(z)
        if len(z) > 2 and np.allclose(steps, steps[0], rtol=1e-9, atol=0.):
            # one factor takes each plane to the next
            step = np.exp(-1j * kz * (z[-1] - z[0]) / (len(z) - 1))
            waves[0] = wave * np.exp(-1j * kz * z[0])
            for n in range(1, len(z)):
                np.multiply(waves[n-1], step, out=waves[n])
        else:
            for n, height in enumerate(z):
                waves[n] = wave * np.exp(-1j * kz * height)
        return np.asarray(ifft2(waves,
                                workers=self.workers,
                                overwrite_x=True))

    def deconvolve(self,
                   region: Region,
                   heights: NDArray,
                   chi: float = 0.02) -> NDArray:
        '''The intensity in a volume, without most of the light around it.

        The intensity of the field is deconvolved with that of a point, which
        the same propagator makes, so there is nothing to calibrate.

        Parameters
        ----------
        region : Region
        heights : array_like
            Evenly spaced heights, on one side of the focal plane [μm].
        chi : float
            Keeps the division stable; the transform of the point's image is
            1 at the origin.  Default: 0.02.

        Returns
        -------
        volume : numpy.ndarray, shape (len(heights), n, n)
            Relative to the largest value.

        Raises
        ------
        ValueError
            If there are fewer than two heights, or they are not evenly
            spaced.

        Notes
        -----
        This removes the haze of light that is out of focus.  It does not make
        the focus shorter than the light at large angles allows, about 1 μm:
        details of an object that are finer than that along the axis, such as
        the tilt of a short rod, do not show.

        The largest values along the first axis, ``volume.max(axis=0)``, are
        an image of the whole object in focus, like a bright-field image with
        a large depth of focus.
        '''
        z = np.asarray(heights, dtype=float)
        steps = np.diff(z)
        if len(steps) == 0 or not np.allclose(steps, steps[0], atol=0.):
            raise ValueError('a volume needs evenly spaced heights, two or '
                             'more')
        intensity = np.abs(self.field(region, z))**2
        offsets = (np.arange(len(z)) - len(z)//2) * (z[1] - z[0])
        point = np.abs(self._propagate(np.ones_like(region.data),
                                       region,
                                       offsets))**2
        # a point at the origin of the transform in the plane; center z too
        kernel = rfftn(ifftshift(point / point.sum(), axes=0),
                       workers=self.workers)
        spectrum = rfftn(intensity, workers=self.workers)
        sharp = irfftn(spectrum * np.conj(kernel) /
                       (np.abs(kernel)**2 + chi**2),
                       intensity.shape,
                       workers=self.workers)
        return sharp / sharp.max()

    def find(self,
             image: NDArray,
             heights: NDArray | None = None,
             threshold: float = 10.,
             separation: float = 1.5) -> pd.DataFrame:
        '''Finds the objects in a whole image, wherever they are in depth.

        The image is refocused at several heights.  An object is a place where
        the light becomes much brighter than it is elsewhere, so patterns that
        overlap are told apart, and their shapes do not matter.

        Parameters
        ----------
        image : numpy.ndarray
            Normalized hologram.  Pixels that are not finite are left out.
        heights : array_like, optional
            Evenly spaced distances from the focal plane to look at [μm].  An
            object on either side of the plane is found.
            Default: 5 to 40 in steps of 2.5.
        threshold : float
            Least brightness of an object, relative to the median over the
            image.  Default: 10.
        separation : float
            Least distance in the plane between two objects [μm].
            Default: 1.5.

        Returns
        -------
        places : pandas.DataFrame
            ``x_p`` and ``y_p`` [pixels] and ``brightness``, the brightest
            first.  :meth:`locate` gives the height and the direction of each.
        '''
        z = np.arange(5., 40.1, 2.5) if heights is None else \
            np.asarray(heights, dtype=float)
        size = self.instrument.magnification
        data = np.where(np.isfinite(image), image - 1., 0.)
        # the margin keeps the light at one edge from the opposite one
        full = [int(next_fast_len(n + int(np.ceil(5. / size))))
                for n in data.shape]
        less = [min(n, int(next_fast_len(int(np.ceil(n * size
                                                     / self.spacing)))))
                for n in full]
        rows, cols = (np.r_[:m - m//2, n - m//2:n]
                      for n, m in zip(full, less, strict=True))
        spectrum = fft2(data, full, workers=self.workers)[np.ix_(rows, cols)]
        qy, qx = (2.*np.pi * fftfreq(n, size)[keep]
                  for n, keep in zip(full, (rows, cols), strict=True))
        k = self.wavenumber
        qsq = qx**2 + qy[:, None]**2
        lit = qsq < (self.aperture * k)**2
        kz = np.sqrt(np.where(lit, k**2 - qsq, k**2)) - k
        light = np.zeros(less)
        for height in z:
            wave = ifft2(spectrum * lit * np.exp(-1j * kz * height),
                         workers=self.workers)
            spots = gaussian_filter(np.abs(wave)**2, 0.5 / self.spacing)
            np.maximum(light, spots, out=light)
        scale = np.array(full) / less
        light = light[:int(np.ceil(data.shape[0] / scale[0])),
                      :int(np.ceil(data.shape[1] / scale[1]))]
        reach = 2 * int(np.ceil(separation / self.spacing)) + 1
        light /= max(float(np.median(light)), 1e-300)
        row, col = np.nonzero((light == maximum_filter(light, reach))
                              & (light > threshold))
        places = pd.DataFrame({'x_p': col * scale[1],
                               'y_p': row * scale[0],
                               'brightness': light[row, col]})
        return places.sort_values('brightness',
                                  ascending=False,
                                  ignore_index=True)

    def locate(self,
               region: Region,
               heights: NDArray | None = None) -> pd.Series:
        '''Height and direction of the object in the middle of the region.

        For an object of a few μm or less, which is looked for within 2.5 μm of
        the middle.  Look in the volume of :meth:`deconvolve` for others.

        Parameters
        ----------
        region : Region
        heights : array_like, optional
            Distances from the focal plane to look at [μm].
            Default: 4 to 40 in steps of 0.5.

        Returns
        -------
        place : pandas.Series
            ``x_p``, ``y_p`` and ``z_p`` [pixels], the azimuth ``phi`` of the
            long axis [rad], and the ``aspect`` ratio of the bright spot.

        Raises
        ------
        ValueError
            If the hologram is blank there.

        Notes
        -----
        ``z_p`` is negative for an object below the focal plane: the field at
        the focus of a transparent object that is denser than the medium is
        :math:`+i` times a positive number on its own side, and
        :math:`-i` times one in the twin image.  Spherical aberration moves
        the focus, by up to a few μm.
        '''
        z = np.arange(4., 40.1, 0.5) if heights is None else \
            np.asarray(heights, dtype=float)
        waves = self.field(region, z)
        near = np.hypot(region.axis, region.axis[:, None]) < 2.5
        intensity = np.abs(waves)**2 * near
        if not intensity.any():
            raise ValueError('the hologram is blank around the place')
        # the light is in the fewest pixels where it is in focus
        focus = np.sum(intensity**2, (1, 2)) / np.sum(intensity, (1, 2))
        n = int(np.argmax(focus))
        height = z[n]
        if 0 < n < len(z) - 1:
            before, here, after = focus[n-1:n+2]
            height += (0.5 * (before - after) / (before - 2.*here + after)
                       * (z[n+1] - z[n]))
        weight = np.where(intensity[n] > 0.35 * intensity[n].max(),
                          intensity[n],
                          0.)
        weight /= weight.sum()
        x = float(np.sum(weight * region.axis))
        y = float(np.sum(weight * region.axis[:, None]))
        dx, dy = region.axis - x, region.axis[:, None] - y
        xx, yy, xy = (float(np.sum(weight * v))
                      for v in (dx**2 * np.ones_like(dy),
                                dy**2 * np.ones_like(dx),
                                dx * dy))
        spread = np.hypot(0.5 * (xx - yy), xy)
        side = np.sign(np.sum(weight * waves[n].imag)) or 1.
        size = self.instrument.magnification
        return pd.Series({'x_p': region.center[0] + x / size,
                          'y_p': region.center[1] + y / size,
                          'z_p': side * height / size,
                          'phi': 0.5 * np.arctan2(2.*xy, xx - yy),
                          'aspect': np.sqrt((0.5 * (xx + yy) + spread) /
                                            max(0.5 * (xx + yy) - spread,
                                                1e-12))})
