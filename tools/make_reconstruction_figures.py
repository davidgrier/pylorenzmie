'''Draw the figures of ``docs/reconstruction.rst``.

One shows a recorded hologram of a cell of *E. coli*, from the example that
ships with the package, and what
:class:`~pylorenzmie.reconstruction.RayleighSommerfeld.RayleighSommerfeld`
makes of it.  The other does so for the simulated aggregate of the guide, with
the true places of its spheres.

Usage: python tools/make_reconstruction_figures.py
'''

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from pylorenzmie.reconstruction import RayleighSommerfeld
from pylorenzmie.theory import Instrument, LorenzMie, Particle, Sphere
from pylorenzmie.utilities.example_hologram import example_hologram

DIRECTORY = Path(__file__).resolve().parent.parent / 'docs' / 'images'
CELL = (874, 199)                       # pixels, in ecoli.png
SIZE = 301                              # pixels, of the simulated hologram
PLACES = np.array([(-1.2, -0.6, 11.5),  # μm, as in the guide
                   (0., 0., 12.),
                   (1.1, -0.3, 12.6),
                   (0.4, 1.2, 12.2),
                   (-0.9, 0.9, 13.)])
INK = '#333333'
MARK = '#eb6834'                        # orange, clear on black and white


def cell() -> tuple[RayleighSommerfeld, NDArray, tuple[float, float], NDArray]:
    '''The recorded hologram, with the heights to reconstruct.'''
    instrument = Instrument(wavelength=0.64, magnification=0.173, n_m=1.3315)
    optics = RayleighSommerfeld(instrument, spacing=0.12)
    data = np.asarray(example_hologram('ecoli.png').data)
    return optics, data, CELL, np.arange(-40., -15.9, 0.25)


def aggregate() -> tuple[RayleighSommerfeld,
                         NDArray,
                         tuple[float, float],
                         NDArray]:
    '''The simulated hologram, with the heights to reconstruct.'''
    instrument = Instrument(wavelength=0.447, magnification=0.12, n_m=1.34)
    middle = SIZE // 2
    size = instrument.magnification
    spheres: list[Particle] = [
        Sphere(a_p=0.3,
               n_p=1.42,
               x_p=middle + x / size,
               y_p=middle + y / size,
               z_p=z / size) for x, y, z in PLACES]
    model = LorenzMie(coordinates=LorenzMie.meshgrid((SIZE, SIZE)),
                      particle=spheres,
                      instrument=instrument)
    data = model.hologram().reshape(SIZE, SIZE)
    optics = RayleighSommerfeld(instrument, spacing=0.12)
    return optics, data, (middle, middle), np.arange(8., 16.1, 0.25)


def draw(optics: RayleighSommerfeld,
         data: NDArray,
         center: tuple[float, float],
         heights: NDArray,
         best: float | None = None,
         places: NDArray | None = None) -> Figure:
    '''The hologram, one plane, and two projections of the volume.

    Parameters
    ----------
    optics : RayleighSommerfeld
    data : numpy.ndarray
        Normalized hologram.
    center : tuple of float
        Middle of the region [pixels].
    heights : numpy.ndarray
        Evenly spaced heights [μm].
    best : float, optional
        Height of the refocused image [μm].  Default: that of the brightest
        place of the volume.
    places : numpy.ndarray, optional
        True places (x, y, z) to mark, relative to the center [μm].

    Returns
    -------
    figure : matplotlib.figure.Figure
    '''
    region = optics.region(data, center)
    volume = optics.deconvolve(region, heights)
    if best is None:
        near = np.hypot(region.axis, region.axis[:, None]) < 3.
        best = float(heights[np.argmax((volume * near).max(axis=(1, 2)))])
    image = np.abs(1. + optics.field(region, np.array([best]))[0])**2
    close = np.abs(region.axis) < 3.        # what the side view looks through
    side = volume[:, close].max(axis=1)

    figure = Figure(figsize=(10., 2.75), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 4)
    size = optics.instrument.magnification
    rows, cols = data.shape
    x0, y0 = region.center
    whole = ((-0.5 - x0) * size, (cols - 0.5 - x0) * size,
             (-0.5 - y0) * size, (rows - 0.5 - y0) * size)
    shown = data[np.ix_(np.abs(np.arange(rows) - y0) * size < 12.,
                        np.abs(np.arange(cols) - x0) * size < 12.)]
    contrast = np.percentile(np.abs(shown - 1.), 99.8)
    half = 0.5 * optics.spacing
    first, last = region.axis[0] - half, region.axis[-1] + half
    step = 0.5 * (heights[1] - heights[0])
    plane = (first, last, first, last)
    titles = ('Hologram',
              f'Refocused at {best:.4g} μm'.replace('-', '\u2212'),
              'Volume, from above',
              'Volume, from the side')
    images = (data, image, volume.max(axis=0), side)
    extents = (whole,
               plane,
               plane,
               (first, last, heights[0] - step, heights[-1] + step))
    for n, (axis, title) in enumerate(zip(axes, titles, strict=True)):
        spread = np.abs(images[n] - 1.).max() if n == 1 else 0.
        if n == 0:
            spread = contrast
        low, high = (1. - spread, 1. + spread) if n < 2 else (0., 1.)
        axis.imshow(images[n],
                    extent=extents[n],
                    origin='lower',
                    cmap='gray',
                    vmin=low,
                    vmax=high)
        reach = 12. if n == 0 else 4.
        axis.set_xlim(-reach, reach)
        if n < 3:
            axis.set_ylim(-reach, reach)
        else:
            axis.set_aspect('auto')
            axis.set_box_aspect(1.)
        axis.set_title(title, fontsize=10, color=INK)
        axis.set_xlabel('x [μm]', color=INK)
        axis.set_ylabel('z [μm]' if n == 3 else 'y [μm]', color=INK)
        axis.tick_params(colors=INK, labelsize=8)
        if places is not None and n >= 2:
            axis.plot(places[:, 0],
                      places[:, 2 if n == 3 else 1],
                      'o',
                      markersize=11,
                      markerfacecolor='none',
                      markeredgecolor=MARK,
                      markeredgewidth=1.5)
    return figure


def main() -> None:
    '''Write the figures.'''
    DIRECTORY.mkdir(exist_ok=True)
    figures = {'reconstruction_cell': draw(*cell()),
               'reconstruction_aggregate': draw(*aggregate(),
                                                best=12.,
                                                places=PLACES)}
    for name, figure in figures.items():
        path = DIRECTORY / f'{name}.png'
        figure.savefig(path, dpi=150)
        print(f'wrote {path}')


if __name__ == '__main__':  # pragma: no cover
    main()
