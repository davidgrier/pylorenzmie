'''Score ``CellAnalyzer`` on a simulated movie of swimming cells.

Cells of different shapes swim along their axes, turn, and enter and leave the
field, whose holograms add up as they do in a sample.  The analyzer is given
the wavelength, the pixel size and the index of the medium, and must find the
rest.  Tracks are compared with the truth.

    python tools/benchmark_tracks.py --frames 12 --cells 8 --workers 4

The holograms come from a model of a single kind of cell, so the score says
nothing about cells that this does not describe.
'''

from argparse import ArgumentParser
import logging
import time

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.ndimage import gaussian_filter

OPTICS = {'wavelength': 0.64, 'magnification': 0.173, 'n_m': 1.3315}
SHAPE = (640, 800)          # of an image [pixels]
SPHERICAL = 1.9             # wavelengths
NOISE = 0.02                # of a normalized image


def make_movie(frames: int = 12,
               cells: int = 8,
               seed: int = 0) -> tuple[list[NDArray], pd.DataFrame]:
    '''A movie, and the truth about it.

    Parameters
    ----------
    frames, cells : int
        Number of images, and of cells.
    seed : int
        Seed of the cells and of the noise.

    Returns
    -------
    images : list of numpy.ndarray
        Normalized images.
    truth : pandas.DataFrame
        A row for each cell in each image, with its number in ``cell``.
    '''
    from pylorenzmie.theory import Instrument, Spherocylinder
    from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
        AberratedTMatrixLorenzMie as Model)
    from pylorenzmie.theory.Spherocylinder import canonical, director
    rng = np.random.default_rng(seed)
    size = OPTICS['magnification']
    ny, nx = SHAPE
    where = np.column_stack([rng.uniform(0.05, 0.95, cells) * nx * size,
                             rng.uniform(0.05, 0.95, cells) * ny * size,
                             rng.uniform(-32., -18., cells)])
    theta = rng.uniform(-0.5, 0.5, cells)
    phi = rng.uniform(-np.pi, np.pi, cells)
    speed = rng.uniform(0.3, 2.5, cells)                    # μm per image
    shape = np.column_stack([rng.uniform(0.40, 0.52, cells),
                             rng.uniform(0.9, 2.4, cells),
                             rng.uniform(1.355, 1.375, cells)])
    model = Model(coordinates=Model.meshgrid(SHAPE),
                  instrument=Instrument(**OPTICS),
                  spherical=SPHERICAL)
    images, rows = [], []
    for frame in range(frames):
        total = np.ones(SHAPE)
        for n in range(cells):
            x, y, z = where[n]
            angles = canonical(theta[n], phi[n])
            values = {'x_p': x / size, 'y_p': y / size, 'z_p': z / size,
                      'a_p': shape[n, 0], 'l_p': shape[n, 1],
                      'n_p': shape[n, 2],
                      'theta': angles[0], 'phi': angles[1]}
            if (-20. < values['x_p'] < nx + 20.
                    and -20. < values['y_p'] < ny + 20.):
                model.particle = Spherocylinder(**values)
                model.fix_order()
                # the light of different cells hardly interferes with itself
                total += model.hologram().reshape(SHAPE) - 1.
                rows.append({'frame': frame, 'cell': n, **values})
            where[n] += speed[n] * director(theta[n], phi[n])
            theta[n] = np.clip(theta[n] + rng.normal(0., 0.1), -0.9, 0.9)
            phi[n] += rng.normal(0., 0.15)
        shared = np.asarray(
            gaussian_filter(rng.normal(size=SHAPE), 0.5), dtype=float)
        images.append(total + NOISE * shared / shared.std())
    return images, pd.DataFrame(rows)


def score(tracks: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    '''How the tracks compare with the truth.

    Only cells whose centers are at least 3 μm inside of the image count.

    Returns
    -------
    score : dict
        ``found``, the fraction of the places of the cells that are found;
        ``false``, the number of places where there is no cell; ``breaks``,
        how often a cell changes its number; and the median errors ``xy``
        [μm], ``z`` [μm], ``angle`` [rad, up to the sign of the tilt], ``a_p``
        [μm], ``l_p`` [μm] and ``n_p``.  ``sign`` is the fraction of the tilts
        above 0.15 rad whose sign is right.
    '''
    from pylorenzmie.theory.Spherocylinder import director
    size = OPTICS['magnification']
    edge = 3. / size
    ny, nx = SHAPE
    rows, false = [], 0
    cells = truth.to_dict('records')
    for spot in tracks.to_dict('records'):
        near = [cell for cell in cells if cell['frame'] == spot['frame']]
        away = np.array([size * np.hypot(cell['x_p'] - spot['x_p'],
                                         cell['y_p'] - spot['y_p'])
                         for cell in near])
        if len(near) == 0 or away.min() > 1.5:
            false += 1
            continue
        cell = near[int(np.argmin(away))]
        axis = director(spot['theta'], spot['phi'])
        same, other = (np.arccos(min(1., abs(axis @ director(
            sign * cell['theta'], cell['phi'])))) for sign in (1, -1))
        rows.append({'frame': spot['frame'],
                     'cell': cell['cell'],
                     'particle': spot['particle'],
                     'xy': away.min(),
                     'z': size * abs(spot['z_p'] - cell['z_p']),
                     'angle': min(same, other),
                     'sign': (np.nan if abs(cell['theta']) < 0.15
                              else float(same < other)),
                     **{name: abs(spot[name] - cell[name])
                        for name in ('a_p', 'l_p', 'n_p')}})
    inside = truth[truth['x_p'].between(edge, nx - edge)
                   & truth['y_p'].between(edge, ny - edge)]
    matched = pd.DataFrame(rows)
    if len(matched) == 0:
        return {'found': 0., 'false': float(false)}
    keys = set(zip(matched['frame'], matched['cell'], strict=True))
    found = sum(key in keys for key in zip(inside['frame'],
                                           inside['cell'],
                                           strict=True))
    changes = matched.sort_values('frame').groupby('cell')['particle']
    result = {'found': found / len(inside),
              'false': float(false),
              'breaks': float(sum(np.count_nonzero(np.diff(group.to_numpy()))
                                  for _, group in changes)),
              'sign': float(np.nanmean(matched['sign'].to_numpy()))}
    for name in ('xy', 'z', 'angle', 'a_p', 'l_p', 'n_p'):
        result[name] = float(np.median(matched[name].to_numpy()))
    return result


def main() -> None:
    '''Make a movie, track its cells, and print the score.'''
    from pylorenzmie.analysis.CellAnalyzer import CellAnalyzer
    from pylorenzmie.theory import Instrument
    parser = ArgumentParser(description='Score the tracking of cells.')
    parser.add_argument('--frames', type=int, default=12)
    parser.add_argument('--cells', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    images, truth = make_movie(args.frames, args.cells, args.seed)
    tracker = CellAnalyzer(Instrument(**OPTICS), workers=args.workers)
    start = time.perf_counter()
    tracks = tracker.analyze(images)
    elapsed = time.perf_counter() - start
    for name, value in score(tracks, truth).items():
        print(f'{name:>7} {value:.3f}')
    print(f'aberration {tracks.attrs["spherical"]:.2f} ({SPHERICAL})')
    print(f'{elapsed:.1f} s, {elapsed / args.frames:.2f} s for each image')


if __name__ == '__main__':  # pragma: no cover
    main()
