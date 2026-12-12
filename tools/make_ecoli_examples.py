'''Render the synthetic holograms of rod-like cells that ecolitool opens.

Each image is the hologram of one spherocylinder, computed with
:class:`~pylorenzmie.theory.TMatrixLorenzMie.TMatrixLorenzMie` at the default
optics of ecolitool, with noise, quantized to 8 bits of a camera whose
background is ``BACKGROUND`` gray levels.  Open one with, for example::

    ecolitool docs/tutorials/ecoli_oblique.png --background 128

The truth of each cell is in ``EXAMPLES`` and in ``docs/ecolitool.rst``.

Usage: python tools/make_ecoli_examples.py
'''

from pathlib import Path

import numpy as np
from PIL import Image

from pylorenzmie.theory import Instrument, Spherocylinder
from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie

SIZE = 161                  # pixels
BACKGROUND = 128            # gray levels of the empty field
NOISE = 0.02                # of the normalized hologram
INSTRUMENT = {'wavelength': 0.447, 'magnification': 0.048, 'n_m': 1.34}

#: The cells.  Lengths are in um, angles in radians, positions in pixels.
CENTER = 0.5 * (SIZE - 1)
EXAMPLES = {
    # tilted out of the plane by 35 degrees, azimuth 40 degrees: the sign of
    # the tilt is determined
    'ecoli_oblique': {'x_p': CENTER + 1.3, 'y_p': CENTER - 0.8, 'z_p': 140.,
                      'a_p': 0.46, 'l_p': 1.9, 'n_p': 1.385,
                      'theta': 0.61, 'phi': 0.70},
    # nearly end-on: the pattern is almost round, and the cell is longer
    # than it looks
    'ecoli_endon': {'x_p': CENTER - 0.9, 'y_p': CENTER + 1.4, 'z_p': 120.,
                    'a_p': 0.5, 'l_p': 2.3, 'n_p': 1.39,
                    'theta': 1.0, 'phi': -0.5},
    # in the imaging plane: the sign of the tilt is not determined
    'ecoli_inplane': {'x_p': CENTER + 0.6, 'y_p': CENTER + 0.4, 'z_p': 110.,
                      'a_p': 0.47, 'l_p': 1.8, 'n_p': 1.38,
                      'theta': 0.04, 'phi': -0.35},
}

DIRECTORY = Path(__file__).parent.parent / 'docs' / 'tutorials'


def render(cell: dict, seed: int) -> np.ndarray:
    '''Return the 8-bit image of a cell, shape (SIZE, SIZE).

    Parameters
    ----------
    cell : dict
        Properties of the spherocylinder.
    seed : int
        Seed of the noise.
    '''
    coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))
    model = TMatrixLorenzMie(coordinates=coordinates,
                             instrument=Instrument(**INSTRUMENT))
    model.single(Spherocylinder).properties = cell
    noise = np.random.default_rng(seed).normal(size=coordinates.shape[1])
    data = (model.hologram() + NOISE * noise).reshape(SIZE, SIZE)
    return np.clip(np.round(BACKGROUND * data), 0, 255).astype(np.uint8)


def main() -> None:
    '''Write the images.'''
    for seed, (name, cell) in enumerate(EXAMPLES.items()):
        path = DIRECTORY / f'{name}.png'
        Image.fromarray(render(cell, seed)).save(path)
        print(f'wrote {path}')


if __name__ == '__main__':  # pragma: no cover
    main()
