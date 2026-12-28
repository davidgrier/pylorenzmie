'''Estimate the noise in an image.'''
import numpy as np
from numpy.typing import NDArray

_IQR = 1.3489795         # interquartile range of a unit Gaussian


def _second_difference(image: NDArray[np.floating],
                       step: int) -> NDArray[np.floating]:
    '''Second difference along the first axis, over ``step`` pixels.'''
    return image[2 * step:] - 2. * image[step:-step] + image[:-2 * step]


def _width(values: NDArray[np.floating]) -> float:
    '''Standard deviation of Gaussian values, from their quartiles.

    The values of a digitized image repeat.  Each distinct one stands for
    the middle of its share of the distribution, and the quartiles are
    interpolated between them: a quartile that is one of the values would
    make the width a multiple of the gray level.
    '''
    distinct, counts = np.unique(values, return_counts=True)
    middle = (np.cumsum(counts) - 0.5 * counts) / values.size
    low, high = np.interp((0.25, 0.75), middle, distinct)
    return float(high - low) / _IQR


def estimate_noise(image: NDArray[np.floating],
                   separation: int = 1) -> float:
    '''Estimate the standard deviation of the pixel noise in an image.

    The estimate applies a second-difference filter in both directions,
    which removes smooth structure such as the fringes of a hologram, and
    takes the robust width of its response (from the quartiles), so that a
    particle or sharp feature in a small part of the image does not change
    it.  It is exact for white Gaussian noise.  The filter compares pixels
    that are ``separation`` apart, and does not see the noise that they
    share: a wider separation includes noise that is correlated over a few
    pixels, and also takes finer fringes for noise.

    Parameters
    ----------
    image : numpy.ndarray
        Two-dimensional image, normalized so that the background is 1.
    separation : int, optional
        Distance between the pixels that are compared, in pixels.
        Default: 1, for noise that is independent from pixel to pixel.

    Returns
    -------
    sigma : float
        Estimate of the standard deviation of the noise, in the units of
        the image.

    Raises
    ------
    ValueError
        If ``separation`` is less than 1, or if the image is not
        two-dimensional with at least ``2 * separation + 1`` pixels on a
        side, or has no block of 3 by 3 finite pixels at that separation.

    Notes
    -----
    The filter is that of the reference for a separation of 1.  The sum of
    its squared entries is 36, so white noise of standard deviation sigma
    gives a response of 6 sigma.

    Pixels that are NaN or infinite, as where a background is no brighter
    than the dark count, are left out, with the neighbors whose response
    they would spoil.

    References
    ----------
    J. Immerkaer, "Fast noise variance estimation," Computer Vision and
    Image Understanding **64**, 300-302 (1996).
    '''
    if separation < 1:
        raise ValueError(f'the separation {separation} is less than 1')
    image = np.asarray(image, dtype=float)
    side = 2 * separation + 1
    if image.ndim != 2 or min(image.shape) < side:
        raise ValueError(f'an image with at least {side} pixels on a side is '
                         f'required, not shape {image.shape}')
    image = np.where(np.isfinite(image), image, np.nan)
    rows = _second_difference(image, separation)
    response = _second_difference(rows.T, separation)
    response = response[np.isfinite(response)]
    if response.size == 0:
        raise ValueError('the image has no block of 3 by 3 finite pixels')
    # equal responses of a digitized image that was divided by a background
    # differ by its rounding error, in single or double precision: make them
    # equal again
    grain = 1e-6 * float(np.nanmax(np.abs(image))) or 1.
    return _width(np.round(response / grain)) * grain / 6.
