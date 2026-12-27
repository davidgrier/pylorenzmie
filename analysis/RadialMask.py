'''Pixel subsets that favor the outer fringes.

:class:`RadialMask` is a :class:`~pylorenzmie.analysis.Mask.Mask` whose pixels
are chosen with a probability that increases with the distance from the
center of the image, which emphasizes the outer interference rings in a fit.
The pixels are chosen independently, so the number of pixels varies a little
from draw to draw, and the ``seed`` of the mask makes the draw reproducible.
'''

import numpy as np

from pylorenzmie.analysis.Mask import Mask


class RadialMask(Mask):
    '''Pixel selection mask with radially-weighted sampling probability.

    Overrides ``Mask._select`` to sample pixels
    with a probability that varies with radial distance from the image center.

    The probability is ``a + b r``, with ``r`` the distance from the center
    in units of the half width and the half height of the image, and its
    mean over the image is ``fraction``.  When ``fraction <= 0.5`` the center
    has probability zero (``a = 0``); probability increases toward the edges,
    emphasizing the outer ring fringes of a holographic pattern. When
    ``fraction > 0.5`` all pixels have a nonzero selection probability
    (``a = 2 fraction - 1`` at the center); the distribution becomes more
    uniform as ``fraction`` → 1.

    Inherits all parameters from :class:`~pylorenzmie.analysis.Mask.Mask`,
    including ``seed``. Pixels are selected independently, so the number
    selected varies from draw to draw. '''

    def _select(self) -> None:
        if self.shape is None:
            return
        h, w = self.shape
        x = np.linspace(-1., 1., w)
        y = np.linspace(-1., 1., h)
        r = np.hypot.outer(y, x)

        f = min(max(self.fraction, 0.), 1.)
        a = max(2. * f - 1., 0.)
        p = a + (f - a) * r / r.mean()
        self._mask = p >= self._generator().random(self.shape)


if __name__ == '__main__':  # pragma: no cover
    RadialMask.example()
