'''Draw the figure of ``docs/motionblur.rst``.

Two simulated holograms, of a sphere that stands still and of one that moves
during the exposure, and the displacements that
:class:`~pylorenzmie.analysis.MotionBlur.MotionBlur` measures in simulated
holograms with noise.

Usage: python tools/make_motionblur_figure.py
'''

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from pylorenzmie.analysis import MotionBlur
from pylorenzmie.analysis.MotionBlur import blurred
from pylorenzmie.lib.lmtypes import Image
from pylorenzmie.theory import Instrument, LorenzMie, Sphere

FILE = (Path(__file__).resolve().parent.parent
        / 'docs' / 'images' / 'motionblur.png')
INSTRUMENT = Instrument(wavelength=0.447, magnification=0.12, n_m=1.34)
SIZE = 501                              # pixels
MIDDLE = SIZE // 2
MOTION, ANGLE = 8., np.radians(40.)     # of the picture: pixels, radians
LENGTHS = np.arange(0., 13.)            # of the graph: pixels
REPEATS = 8
NOISE = 0.03
INK = '#333333'
MARK = '#eb6834'                        # orange, clear on black and white


def hologram(z_p: float) -> Image:
    '''Hologram of a sphere of polystyrene that stands still.'''
    model = LorenzMie(coordinates=LorenzMie.meshgrid((SIZE, SIZE)),
                      particle=Sphere(x_p=MIDDLE,
                                      y_p=MIDDLE,
                                      z_p=z_p,
                                      a_p=0.5,
                                      n_p=1.6),
                      instrument=INSTRUMENT)
    return model.hologram().reshape(SIZE, SIZE)


def moving(image: Image, length: float, angle: float) -> Image:
    '''The hologram, if the sphere moves.'''
    return blurred(image, length * np.cos(angle), length * np.sin(angle))


def measurements() -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    '''True and measured displacements [pixels].'''
    rng = np.random.default_rng(0)
    blur = MotionBlur(INSTRUMENT)
    true, measured = [], []
    for _ in range(REPEATS):
        z_p = rng.uniform(700., 1000.)
        still = hologram(z_p)
        for length in LENGTHS:
            image = moving(still, length, rng.uniform(0., np.pi))
            image = image + rng.normal(0., NOISE, image.shape)
            result = blur.measure(image, MIDDLE, MIDDLE, z_p)
            true.append(length)
            measured.append(result.displacement)
    return np.array(true), np.array(measured)


def picture(axes: Axes, image: Image, title: str) -> None:
    '''A hologram in shades of gray.'''
    axes.imshow(image, cmap='gray', vmin=0.75, vmax=1.25)
    axes.set_title(title, color=INK, fontsize=11)
    axes.set_axis_off()


def main() -> None:
    figure = Figure(figsize=(11., 4.2), layout='constrained')
    FigureCanvasAgg(figure)
    still, blur, graph = figure.subplots(1, 3)
    image = hologram(800.)
    picture(still, image, 'Standing still')
    picture(blur, moving(image, MOTION, ANGLE), 'Moving during the exposure')
    half = 45. * np.array([np.cos(ANGLE), np.sin(ANGLE)])
    blur.annotate('',
                  xy=MIDDLE + half,
                  xytext=MIDDLE - half,
                  arrowprops=dict(arrowstyle='->', color=MARK, lw=2.5))
    true, measured = measurements()
    ends = [0., LENGTHS[-1] + 0.5]
    graph.plot(ends, ends, color='#999999', lw=1.)
    graph.plot(true, measured, 'o', ms=4., color=MARK, alpha=0.6, mew=0.)
    graph.set_xlabel('true displacement [pixels]', color=INK)
    graph.set_ylabel('measured displacement [pixels]', color=INK)
    graph.set_aspect('equal')
    graph.spines[['top', 'right']].set_visible(False)
    figure.savefig(FILE, dpi=110)


if __name__ == '__main__':
    main()
