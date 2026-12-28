'''Score the analysis of rod-like cells on simulated cells and microscopes.

Each hologram has one cell, with a wavelength, a pixel size, a height on
either side of the focal plane, a spherical aberration, a noise, a shape and
an orientation drawn at random.  The analysis is given what a user would
know, the wavelength, the pixel size and the index of the medium, and must
find the rest: ``CellLocalizer`` finds the cell and ``CapsuleEstimator`` fits
it and the aberration.

    python tools/benchmark_cells.py --cells 32 --workers 5

A cell is right if its height is within 1 μm, its axis within 0.2 rad (or that
of its mirror image: the sign of the tilt is scored apart), its radius within
10% and its length within 0.3 μm.  One that is wrong though its reduced
chi-squared is good is the worst outcome, and is counted.  The holograms come
from the model that is fitted, so the score says nothing about cells that the
model does not describe.
'''

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import logging
from multiprocessing import get_context
import os
import time

import numpy as np
from scipy.ndimage import gaussian_filter

SIZE = 321          # side of a hologram [pixels]
SEED = 1000         # of the first cell
LIMIT = 240.        # an estimate is stopped after this time [s]
GOOD = 1.2          # a reduced chi-squared that looks right


class TooSlow(Exception):
    '''Raised in an estimate that has taken too long.'''


@dataclass
class Cell:
    '''A simulated hologram, and the truth about it.'''

    image: np.ndarray
    truth: dict[str, float]
    optics: dict[str, float]


def make_cell(number: int) -> Cell:
    '''The hologram of a cell with that number, the same at every call.'''
    from pylorenzmie.theory import Instrument
    from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
        AberratedTMatrixLorenzMie as Model)
    from pylorenzmie.theory.Sphere import ModelDomainError
    rng = np.random.default_rng(SEED + number)
    while True:
        wavelength = float(rng.choice([0.447, 0.532, 0.64, 0.66]))
        magnification = float(rng.choice([0.065, 0.1, 0.135, 0.173]))
        n_m = rng.uniform(1.33, 1.34)
        height = rng.choice([-1, 1]) * rng.uniform(6., 30.)      # [μm]
        truth = {'x_p': SIZE / 2 + rng.uniform(-8., 8.),
                 'y_p': SIZE / 2 + rng.uniform(-8., 8.),
                 'z_p': height / magnification,
                 'a_p': rng.uniform(0.38, 0.55),
                 'l_p': rng.uniform(0.8, 2.6),
                 'n_p': n_m + rng.uniform(0.025, 0.06),
                 'theta': rng.uniform(-0.8, 0.8),
                 'phi': rng.uniform(-1.57, 1.57)}
        truth = {name: float(value) for name, value in truth.items()}
        spherical = rng.uniform(-2.5, 2.5)
        noise = rng.uniform(0.01, 0.025)
        optics = {'wavelength': wavelength,
                  'magnification': magnification,
                  'n_m': n_m}
        model = Model(coordinates=Model.meshgrid((SIZE, SIZE)),
                      instrument=Instrument(**optics),
                      spherical=spherical)
        model.properties = truth
        try:
            model.fix_order()
            image = model.hologram().reshape(SIZE, SIZE)
        except ModelDomainError:        # too long for the wavelength
            continue
        # the noise of neighboring pixels is shared, as in recorded images
        shared = np.asarray(
            gaussian_filter(rng.normal(size=image.shape), 0.5), dtype=float)
        return Cell(image + noise * shared / shared.std(),
                    {**truth, 'spherical': spherical},
                    optics)


def judge(fit: dict[str, float],
          truth: dict[str, float],
          magnification: float) -> dict[str, bool]:
    '''Which parts of a fit are right.'''
    from pylorenzmie.theory.Spherocylinder import director
    axis = director(fit['theta'], fit['phi'])

    def angle(sign: int) -> float:
        other = director(sign * truth['theta'], truth['phi'])
        return float(np.arccos(min(1., abs(axis @ other))))

    pose = (abs(fit['z_p'] - truth['z_p']) * magnification < 1.
            and min(angle(1), angle(-1)) < 0.2)
    size = (abs(fit['a_p'] / truth['a_p'] - 1.) < 0.1
            and abs(fit['l_p'] - truth['l_p']) < 0.3)
    return {'pose': pose,
            'size': size,
            'right': pose and size,
            'sign': angle(1) <= angle(-1)}


def analyze_fast(cell: Cell, center: tuple[float, float]) -> dict:
    '''Fit the cell with the approximation of weak scattering.'''
    from pylorenzmie.analysis.FastCapsuleEstimator import FastCapsuleEstimator
    from pylorenzmie.theory import Instrument
    estimator = FastCapsuleEstimator(Instrument(**cell.optics))
    start = time.perf_counter()
    fit = estimator.estimate(cell.image, center)
    elapsed = time.perf_counter() - start
    return {**judge(fit.to_dict(), cell.truth, cell.optics['magnification']),
            'chi2': fit['unexplained'],
            'dchi2': fit['dchi2'],
            'spherical': fit['spherical'] - cell.truth['spherical'],
            'time': elapsed}


def analyze(number: int, fast: bool = False) -> dict:
    '''Find and fit the cell with that number, and score the result.'''
    logging.disable(logging.WARNING)
    from pylorenzmie.analysis.CapsuleEstimator import CapsuleEstimator
    from pylorenzmie.analysis.CellLocalizer import CellLocalizer
    from pylorenzmie.analysis.Hologram import Hologram
    from pylorenzmie.theory import Instrument
    from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
        AberratedTMatrixLorenzMie as Model)
    from pylorenzmie.utilities import estimate_noise
    cell = make_cell(number)
    truth, magnification = cell.truth, cell.optics['magnification']
    score = {'number': number, 'found': False, 'right': False, 'pose': False,
             'chi2': np.inf,
             'sign': False, 'dchi2': 0., 'spherical': np.nan, 'time': 0.,
             'error': ''}
    localizer = CellLocalizer()
    localizer.magnification = magnification
    found = localizer.localize(cell.image, maxfeatures=1)
    if len(found) == 0:
        return score
    x_p, y_p = float(found.x_p[0]), float(found.y_p[0])
    distance = np.hypot(x_p - truth['x_p'], y_p - truth['y_p'])
    score['found'] = bool(distance * magnification < 0.6)
    if fast:
        return {**score, **analyze_fast(cell, (x_p, y_p))}
    corner, width, height = found.bbox[0]
    hologram = Hologram(localizer.crop(cell.image, found.bbox[0]),
                        corner=corner)
    noise = estimate_noise(np.asarray(hologram.data, dtype=float), 3)
    start = time.perf_counter()

    def check() -> None:
        if time.perf_counter() - start > LIMIT:
            raise TooSlow

    model = Model(instrument=Instrument(**cell.optics, noise=noise))
    estimator = CapsuleEstimator(model=model,
                                 vary=('spherical',),
                                 check=check)
    estimator.center = (x_p, y_p)
    try:
        estimator.estimate(hologram)
    except Exception as error:          # it is a score of zero, not the end
        score['error'] = type(error).__name__
    else:
        result = estimator.result
        assert result is not None
        fit = result.best.params
        score.update(judge(fit, truth, magnification),
                     chi2=result.best.redchi,
                     dchi2=result.dchi2,
                     spherical=fit['spherical'] - truth['spherical'])
    score['time'] = time.perf_counter() - start
    score['pixels'] = width * height
    return score


def main() -> None:
    '''Analyze the cells, and print the scores.'''
    parser = ArgumentParser(
        description='Score the analysis of simulated rod-like cells.')
    parser.add_argument('--cells', type=int, default=32)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fast',
                        action='store_true',
                        help='score FastCapsuleEstimator; chi2 is then the '
                        'part of the hologram that is not explained')
    options = parser.parse_args()
    # before the workers start: they share the processor
    threads = max(1, (os.cpu_count() or 1) // options.workers)
    os.environ.setdefault('NUMBA_NUM_THREADS', str(threads))
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    numbers = range(options.first, options.first + options.cells)
    scores = []
    with ProcessPoolExecutor(options.workers, get_context('spawn')) as pool:
        for score in pool.map(partial(analyze, fast=options.fast),
                              numbers):
            scores.append(score)
            print(f'{score["number"]:4d} '
                  f'{"right" if score["right"] else "WRONG":5s} '
                  f'found {score["found"]!s:5s} '
                  f'chi2 {score["chi2"]:6.2f} '
                  f'spherical {score["spherical"]:+5.2f} '
                  f'{score["time"]:6.2f} s {score["error"]}',
                  flush=True)
    total = len(scores)
    wrong = [s for s in scores if not s['right']]
    silent = ('not scored' if options.fast else
              str(sum(s['chi2'] < GOOD for s in wrong)))
    sure = [s for s in scores if s['right'] and s['dchi2'] > 60.]
    times = [s['time'] for s in scores]
    print(f'found {sum(s["found"] for s in scores)} of {total}\n'
          f'right {total - len(wrong)} of {total}\n'
          f'wrong with a good chi-squared: {silent}\n'
          f'sign of the tilt right: {sum(s["sign"] for s in sure)} of '
          f'{len(sure)} with evidence\n'
          f'time: median {np.median(times):.1f} s, longest {max(times):.1f} s')


if __name__ == '__main__':  # pragma: no cover
    main()
