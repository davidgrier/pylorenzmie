'''Find cells, with boxes that fit the reach of their fringes.'''

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import fftconvolve
import trackpy as tp

from pylorenzmie.analysis.Localizer import Localizer
from pylorenzmie.lib import Azimuthal
from pylorenzmie.lib.lmtypes import Image

#: Size of a pixel [μm/pixel] for which the lengths in pixels are chosen.
_PIXEL = 0.173


class CellLocalizer(Localizer):
    '''A :class:`~pylorenzmie.analysis.Localizer.Localizer` for weak
    scatterers that are not round, such as bacteria.

    The circle transform proposes places, on an image whose pixels have been
    averaged to about ``coarse`` μm, so that the camera and the objective do
    not matter.  It is made for round patterns, and is off by many pixels for
    a cell.  The hologram of a cell is nearly the same when it is turned by
    180 degrees about the center of the cell, so each place moves to the
    center of symmetry near it.  Places that lead to one center are one cell,
    and the cells are ranked by the strength of the symmetric pattern.

    The box of a ``Localizer`` counts the crossings of the radial profile
    through 1.  The fringes of a cell are weak and are not circles, so its
    profile hardly has any, and where the background is a few percent from
    1 the count goes on far beyond the cell.  This class compares each ring
    around the cell with the background near it: the box ends where the
    root-mean-square departure from the level of the background, around the
    ring, is that of the background itself.

    It is not for spheres.  The fringes of a sphere that scatters strongly
    fill the ring that is taken for the background, and the box is then too
    small.

    ``nfringes`` has no effect.  Inherits everything else.

    Attributes
    ----------
    magnification : float
        Size of a pixel, in μm.  Default: 0.173.
    background : tuple[float, float]
        Inner and outer radius [μm] of the ring that is taken for the
        background.  In a small image it starts halfway to the farthest
        corner.  Default: ``(14., 28.)``.
    contrast : float
        Departure, relative to that of the background, down to which a ring
        belongs to the cell.  Default: 1.1.
    coarse : float
        Size of a pixel [μm] of the image that the circle transform sees,
        at least.  Default: 0.25.
    '''

    magnification: float = _PIXEL
    background: tuple[float, float] = (14., 28.)
    contrast: float = 1.1
    coarse: float = 0.25

    # rings that are averaged, and that must be quiet for the box to end
    _WIDTH = 5
    _QUIET = 6
    # half of the side of the pattern whose symmetry is measured, how far the
    # center can be from the place that is proposed, and how near two centers
    # of one cell can be [μm]
    _PATTERN = 8.
    _REACH = 3.
    _SAME = 1.
    # places that are looked at for each cell that is asked for
    _PLACES = 4

    def localize(self,          # pyright: ignore[reportIncompatibleMethodOverride] a list of images goes to the base class
                 image: Any,
                 diameter: int | None = None,
                 nfringes: int | None = None,
                 maxfeatures: int | None = None,
                 check: Callable[[], None] | None = None,
                 percentile: int | None = None,
                 separation: float | None = None,
                 **kwargs: Any) -> Any:
        if isinstance(image, list):
            return [self.localize(one,
                                  diameter,
                                  nfringes,
                                  maxfeatures,
                                  check,
                                  percentile,
                                  separation,
                                  **kwargs)
                    for one in image]
        image = np.where(np.isfinite(image), image, 1.)
        image = np.clip(image, *self.limits)
        binning = max(1, round(self.coarse / self.magnification))
        places = tp.locate(
            self._circletransform.transform(_average(image, binning)),
            self.diameter if diameter is None else diameter,
            characterize=False,
            percentile=self.percentile if percentile is None else percentile,
            separation=self.separation if separation is None else separation,
            **kwargs)
        nfound = len(places)
        if maxfeatures is not None:
            places = places.nlargest(self._PLACES * maxfeatures, 'mass')
        smooth = gaussian_filter(image, 0.5 * binning)
        cells: list[tuple[float, float, float]] = []
        for x, y in places[['x', 'y']].to_numpy(dtype=float):
            if check is not None:
                check()
            offset = 0.5 * (binning - 1)
            cells.append(self._center(smooth,
                                      binning * x + offset,
                                      binning * y + offset))
        cells.sort(key=lambda cell: -cell[2])
        kept: list[tuple[float, float, float]] = []
        for cell in cells:
            if all(np.hypot(cell[0] - other[0], cell[1] - other[1])
                   * self.magnification > self._SAME for other in kept):
                kept.append(cell)
        merged = len(cells) - len(kept)
        rows = []
        for x_p, y_p, mass in kept[:maxfeatures]:
            if check is not None:
                check()
            r_p = np.array([x_p, y_p])
            radius = self._radius(image, r_p, 0)
            rows.append({'x_p': x_p,
                         'y_p': y_p,
                         'bbox': _box(image.shape, r_p, radius),
                         'mass': mass})
        result = pd.DataFrame(rows, columns=['x_p', 'y_p', 'bbox', 'mass'])
        result.attrs['nfound'] = nfound - merged
        return result

    detect = localize

    def _center(self,
                image: NDArray[np.floating],
                x: float,
                y: float) -> tuple[float, float, float]:
        '''The center of symmetry near a place, and the strength of the
        symmetric pattern about it.'''
        ny, nx = image.shape
        half = max(round(self._PATTERN / self.magnification), 4)
        reach = max(round(self._REACH / self.magnification), 1)
        i, j = round(x), round(y)
        wide = half + reach
        # beyond the edge there is nothing
        part = np.zeros((2 * wide + 1, 2 * wide + 1))
        rows = slice(max(j - wide, 0), min(j + wide + 1, ny))
        columns = slice(max(i - wide, 0), min(i + wide + 1, nx))
        inside = image[rows, columns]
        part[rows.start - j + wide:rows.stop - j + wide,
             columns.start - i + wide:columns.stop - i + wide] = (
                 inside - np.mean(inside))
        r = np.arange(-wide, wide + 1)
        window = np.exp(-2. * (r / half)**2)
        part *= np.outer(window, window)
        # the image turned by 180 degrees about c, against the image: the
        # convolution of the image with itself, at 2c
        match = fftconvolve(part, part, mode='same')
        near = slice(wide - 2 * reach, wide + 2 * reach + 1)
        match = match[near, near]
        row, column = np.unravel_index(int(np.argmax(match)), match.shape)
        x_p = np.clip(i + 0.5 * (float(column) - 2 * reach), 0., nx - 1.)
        y_p = np.clip(j + 0.5 * (float(row) - 2 * reach), 0., ny - 1.)
        return float(x_p), float(y_p), float(np.max(match))

    def _radius(self,
                image: Image,
                r_p: np.ndarray,
                nfringes: int) -> float:
        average, deviation = Azimuthal.std(image, r_p)
        inner, outer = (round(edge / self.magnification)
                        for edge in self.background)
        inner = min(inner, len(average) // 2)
        level = np.median(average[inner:outer])
        # rings as wide as those of the pixel that the numbers are for
        scale = max(1., _PIXEL / self.magnification)
        departure = uniform_filter1d(np.hypot(deviation, average - level),
                                     round(self._WIDTH * scale))
        quiet = departure < self.contrast * np.median(departure[inner:outer])
        need = round(self._QUIET * scale)
        # the first rings have too few pixels to tell
        for radius in range(3, min(outer, len(quiet))):
            if quiet[radius:radius + need].all():
                return float(radius)
        return float(min(outer, len(quiet)) - 1)


def _average(image: NDArray[np.floating], n: int) -> NDArray[np.floating]:
    '''The means of blocks of n x n pixels.'''
    if n == 1:
        return image
    ny, nx = (size // n for size in image.shape)
    return image[:ny * n, :nx * n].reshape(ny, n, nx, n).mean(axis=(1, 3))


def _box(shape: tuple[int, ...],
         r_p: np.ndarray,
         radius: float) -> tuple[tuple[int, int], int, int]:
    '''The box about a place, inside an image of that shape.'''
    ny, nx = shape
    x0 = max(int(np.floor(r_p[0] - radius)), 0)
    y0 = max(int(np.floor(r_p[1] - radius)), 0)
    x1 = min(int(np.ceil(r_p[0] + radius)) + 1, nx)
    y1 = min(int(np.ceil(r_p[1] + radius)) + 1, ny)
    return (x0, y0), x1 - x0, y1 - y0


if __name__ == '__main__':  # pragma: no cover
    CellLocalizer.example()
