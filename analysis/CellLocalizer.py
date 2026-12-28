'''Find cells, with boxes that fit the reach of their fringes.'''

import numpy as np
from scipy.ndimage import uniform_filter1d

from pylorenzmie.analysis.Localizer import Localizer
from pylorenzmie.lib import Azimuthal
from pylorenzmie.lib.lmtypes import Image


class CellLocalizer(Localizer):
    '''A :class:`~pylorenzmie.analysis.Localizer.Localizer` for weak
    scatterers that are not round, such as bacteria.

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
    background : tuple[int, int]
        Inner and outer radius [pixels] of the ring that is taken for the
        background.  In a small image it starts halfway to the farthest
        corner.  Default: ``(80, 160)``.
    contrast : float
        Departure, relative to that of the background, down to which a ring
        belongs to the cell.  Default: 1.1.
    '''

    background: tuple[int, int] = (80, 160)
    contrast: float = 1.1

    # rings that are averaged, and that must be quiet for the box to end
    _WIDTH = 5
    _QUIET = 6

    def _radius(self,
                image: Image,
                r_p: np.ndarray,
                nfringes: int) -> float:
        average, deviation = Azimuthal.std(image, r_p)
        inner, outer = self.background
        inner = min(inner, len(average) // 2)
        level = np.median(average[inner:outer])
        departure = uniform_filter1d(np.hypot(deviation, average - level),
                                     self._WIDTH)
        quiet = departure < self.contrast * np.median(departure[inner:outer])
        # the first rings have too few pixels to tell
        for radius in range(3, min(outer, len(quiet))):
            if quiet[radius:radius + self._QUIET].all():
                return float(radius)
        return float(min(outer, len(quiet)) - 1)


if __name__ == '__main__':  # pragma: no cover
    CellLocalizer.example()
