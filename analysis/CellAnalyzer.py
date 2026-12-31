'''Finds, fits and follows every rod-like cell in a sequence of holograms.'''

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
import os
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import trackpy as tp

from pylorenzmie.analysis.FastCapsuleEstimator import FastCapsuleEstimator
from pylorenzmie.reconstruction import RayleighSommerfeld
from pylorenzmie.theory.Instrument import Instrument
from pylorenzmie.theory.Spherocylinder import director
from pylorenzmie.utilities.normalizer import Normalizer
from pylorenzmie.utilities.readimage import imread

_POSE = ['x_p', 'y_p', 'z_p', 'theta', 'phi']
_SHAPE = ['a_p', 'l_p', 'n_p']
_COLUMNS = ['frame', 'particle', *_POSE, *_SHAPE, 'unexplained', 'dchi2']

Source = str | Path | NDArray[Any]

#: Least likeness to a cell of what is worth a fit.  Cells have 0.18 or more,
#: and dust 0.05 or less.
_LEAST = 0.1

#: Least distance of a cell from the focal plane [μm], and what its radius and
#: length [μm] must be below.  A speck of dust in the focal plane is fitted
#: best by something that is not a cell.
_NEAREST = 5.
_LARGEST = {'a_p': 0.95, 'l_p': 5.9}


@dataclass
class CellAnalyzer:
    '''Measures every rod-like cell in every image of a sequence.

    It needs to know the microscope and nothing about the cells:

    1. cells in a few of the images give the spherical aberration, which
       belongs to the microscope and is held fixed from then on;
    2. :class:`~pylorenzmie.reconstruction.RayleighSommerfeld` finds the
       cells of each image, as places where the refocused light is bright,
       and :class:`~pylorenzmie.analysis.FastCapsuleEstimator` fits them.
       The hologram of each cell is taken away before the next one is
       fitted, so patterns can overlap;
    3. the measurements of one cell are linked into a track;
    4. each cell gets one shape from all of its images, and its pose is fitted
       again with that shape, also in images in which it was missed.

    Images are independent of each other in the steps that take time, and are
    shared among several processes.

    Parameters
    ----------
    instrument : Instrument
        Wavelength, pixel size, index of the medium and polarization.
    spherical : float, optional
        Spherical aberration, if it is known.  Default: None, to measure it.
    normalizer : Normalizer, optional
        Divides the images by their background, and finds saturated pixels.
        Default: by the median of each image, which leaves an image that is
        normalized as it is.
    maxcells : int, optional
        Largest number of cells to look for in an image.  Default: 50.
    limit : float, optional
        A fit that leaves more than this fraction of the hologram unexplained
        is not a cell.  Noise is not explained: raise it for cells that are
        faint.  Default: 0.8.
    reach : float, optional
        Farthest that a cell moves from one image to the next [μm], beyond
        what its last step leads to.  Default: 4.
    memory : int, optional
        Number of images in a row in which a cell can be missed.  Default: 2.
    shortest : int, optional
        Number of images that a track needs, at least; fewer if there are
        fewer images.  Default: 3.
    workers : int, optional
        Number of processes, or 1 for none but this one.  Default: None, for
        the number of processors less one, up to 8.
    progress : callable, optional
        Called with the number of steps that are done and the number of all
        steps: each image is one step twice, and up to six are one more if
        the aberration is measured.  It can raise an exception to stop.
        Default: none.

    Notes
    -----
    Cells must be at least 5 μm from the focal plane.

    A script that uses more than one process needs the guard
    ``if __name__ == '__main__':`` around what it does.
    '''

    instrument: Instrument = field(default_factory=Instrument)
    spherical: float | None = None
    normalizer: Normalizer = field(default_factory=Normalizer)
    maxcells: int = 50
    limit: float = 0.8
    reach: float = 4.
    memory: int = 2
    shortest: int = 3
    workers: int | None = None
    progress: Callable[[int, int], None] | None = None

    def analyze(self, images: Sequence[Source]) -> pd.DataFrame:
        '''Tracks the cells of a sequence of images.

        Parameters
        ----------
        images : sequence of str, pathlib.Path or numpy.ndarray
            The images in the order in which they were recorded, or the names
            of their files, which are read when they are needed.

        Returns
        -------
        tracks : pandas.DataFrame
            A row for each cell in each image: ``frame``, the index of the
            image; ``particle``, the number of the cell; its pose (``x_p``,
            ``y_p`` and ``z_p`` [pixels], ``theta`` and ``phi`` [rad]); its
            shape (``a_p`` and ``l_p`` [μm], ``n_p``), the same in all of its
            images; ``unexplained``, the part of the hologram that the fit
            leaves; and ``dchi2``, the evidence of this image for the sign of
            the tilt, negative if the image alone favors the other sign and
            its neighbors decided.  ``attrs['spherical']`` is the aberration.

        Raises
        ------
        ValueError
            If the aberration is not known, and no cell in the images gives
            it, or if there is no image.
        '''
        if len(images) == 0:
            raise ValueError('there are no images')
        workers = self.workers
        if workers is None:
            workers = min(max((os.cpu_count() or 2) - 1, 1), 8)
        workers = min(workers, len(images))
        pool = (nullcontext() if workers == 1 else
                ProcessPoolExecutor(workers, get_context('spawn')))
        with pool as executor:
            count = len(images)
            chosen = np.unique(np.linspace(0, count - 1, 6).astype(int))
            spherical, extra = self.spherical, 0
            if spherical is None:
                extra = len(chosen)
                spherical = self._aberration([images[n] for n in chosen],
                                             extra + 2 * count,
                                             executor)
            task = replace(self, spherical=spherical, progress=None)
            found: list[dict] = []
            jobs = ((task, n, image) for n, image in enumerate(images))
            for n, cells in enumerate(_run(_find, jobs, executor, workers)):
                found += cells
                self._report(extra + n + 1, extra + 2 * count)
            tracks = self._link(found, count)
            wanted = _expected(tracks, count)
            jobs = ((task, n, image, wanted.get(n, []))
                    for n, image in enumerate(images))
            rows: list[dict] = []
            for n, cells in enumerate(_run(_refit, jobs, executor, workers)):
                rows += cells
                self._report(extra + count + n + 1, extra + 2 * count)
        table = self._finish(rows, count)
        table.attrs['spherical'] = spherical
        return table

    def read(self, image: Source) -> NDArray[np.floating]:
        '''An image that is normalized, with NaN where it is saturated.

        Parameters
        ----------
        image : str, pathlib.Path or numpy.ndarray

        Returns
        -------
        image : numpy.ndarray

        Raises
        ------
        OSError
            If a file cannot be read.
        '''
        raw = imread(image) if isinstance(image, str | Path) else image
        if raw is None:
            raise OSError(f'could not read {image}')
        data = np.array(self.normalizer(raw), dtype=float)
        saturated = self.normalizer.saturated(raw)
        if saturated is not None:
            data[saturated] = np.nan
        return data

    def find(self, image: NDArray[np.floating]) -> list[pd.Series]:
        '''Finds and fits the cells of one normalized image.

        Parameters
        ----------
        image : numpy.ndarray
            Normalized image.  Pixels that are not finite are left out.

        Returns
        -------
        cells : list of pandas.Series
            As from the ``estimate`` of a ``FastCapsuleEstimator``, the
            brightest first.
        '''
        places = RayleighSommerfeld(self.instrument).find(image)
        estimator = FastCapsuleEstimator(self.instrument, self.spherical)
        cells: list[pd.Series] = []
        known: list[dict[str, float]] = []
        rest = image
        spots = places[['x_p', 'y_p']].to_numpy(dtype=float)
        for x, y in spots[:self.maxcells]:
            try:
                cell = estimator.estimate(rest, (x, y), least=_LEAST)
            except ValueError:              # not a cell, or at the edge
                continue
            values = _numbers(cell)
            if (self._plausible(values)
                    and all(self._distance(values, other) > 1.
                            for other in known)):
                cells.append(cell)
                known.append(values)
                rest = rest - estimator.hologram(values, image.shape) + 1.
        return cells

    def _plausible(self, cell: Mapping[str, float]) -> bool:
        '''Whether a fit is good, and is that of a cell.'''
        height = abs(cell['z_p']) * self.instrument.magnification
        return (cell['unexplained'] < self.limit
                and height > _NEAREST
                and all(cell[name] < _LARGEST[name] for name in _LARGEST))

    def _distance(self, one: Mapping, other: Mapping) -> float:
        '''Distance in the plane [μm].'''
        return self.instrument.magnification * float(
            np.hypot(one['x_p'] - other['x_p'], one['y_p'] - other['y_p']))

    def _report(self, done: int, total: int) -> None:
        if self.progress is not None:
            self.progress(done, total)

    def _aberration(self,
                    images: Sequence[Source],
                    total: int,
                    executor: Executor | None) -> float:
        '''The aberration on which the cells of some images agree.'''
        task = replace(self, progress=None)
        jobs = ((task, n, image) for n, image in enumerate(images))
        found: list[float] = []
        for n, cells in enumerate(_run(_find, jobs, executor, len(images))):
            found += [cell['spherical'] for cell in cells]
            self._report(n + 1, total)
        values = np.array(found)
        if len(values) == 0:
            raise ValueError('no cell was found from which to measure the '
                             'spherical aberration')
        # the value with the most others near it, and their median
        near = np.abs(values[:, None] - values) < 0.4
        return float(np.median(values[near[np.argmax(near.sum(axis=1))]]))

    def _link(self,
              found: list[dict],
              count: int) -> dict[int, list[dict]]:
        '''The measurements of each cell.'''
        if not found:
            return {}
        table = pd.DataFrame([{name: cell[name] for name in ('frame', *_POSE)}
                              for cell in found])
        size = self.instrument.magnification
        # heights are less certain than places in the plane
        table['x'], table['y'] = size * table['x_p'], size * table['y_p']
        table['z'] = 0.3 * size * table['z_p']
        table['cell'] = np.arange(len(table))
        with _quiet():
            linker = tp.predict.NearestVelocityPredict()
            linked = linker.link_df(table,
                                    self.reach,
                                    memory=self.memory,
                                    pos_columns=['x', 'y', 'z'])
        shortest = min(self.shortest, count)
        tracks = {}
        for _, track in linked.groupby('particle'):
            if len(track) >= shortest:
                cells = [found[n] for n in track.sort_values('frame')['cell']]
                tracks[len(tracks)] = cells
        return tracks

    def _finish(self, rows: list[dict], count: int) -> pd.DataFrame:
        '''The table, with the signs of the tilts that make smooth tracks.'''
        tracks: dict[int, list[dict]] = {}
        for row in rows:
            tracks.setdefault(row['particle'], []).append(row)
        kept: list[dict] = []
        for _, track in sorted(tracks.items()):
            if len(track) >= min(self.shortest, count):
                kept += _signs(track)
        table = pd.DataFrame(kept, columns=_COLUMNS)
        table['particle'] = pd.factorize(table['particle'])[0]
        return table.sort_values(['particle', 'frame'], ignore_index=True)


@contextmanager
def _quiet() -> Iterator[None]:
    '''Keeps trackpy from printing its progress and warnings.'''
    level = tp.logger.level
    tp.quiet()
    try:
        with warnings.catch_warnings():
            # of pandas, about how trackpy calls it
            warnings.simplefilter('ignore', DeprecationWarning)
            yield
    finally:
        tp.logger.setLevel(level)


def _run(work: Callable[[tuple], list[dict]],
         jobs: Iterable[tuple],
         executor: Executor | None,
         workers: int) -> Iterator[list[dict]]:
    '''The results of the jobs in order, with few images in memory at once.'''
    if executor is None:
        yield from map(work, jobs)
        return
    waiting: list = []
    try:
        for job in jobs:
            waiting.append(executor.submit(work, job))
            if len(waiting) > 2 * workers:
                yield waiting.pop(0).result()
        while waiting:
            yield waiting.pop(0).result()
    finally:                    # it was stopped: do not wait for the rest
        for future in waiting:
            future.cancel()


def _numbers(cell: pd.Series) -> dict[str, float]:
    '''The values of a fit as plain numbers.'''
    return {str(name): float(value) for name, value in cell.to_dict().items()}


def _find(job: tuple[CellAnalyzer, int, Source]) -> list[dict]:
    '''The cells of an image.'''
    tracker, frame, source = job
    return [{'frame': frame,
             **_numbers(cell),
             'covariance': cell.attrs['covariance']}
            for cell in tracker.find(tracker.read(source))]


def _shape(cells: list[dict]) -> dict[str, float]:
    '''The shape that the measurements of a cell agree on.

    The length trades with the tilt, and the radius with the index, by amounts
    that differ from image to image: each measurement counts by its
    covariance, and those that are far from the median do not.
    '''
    values = np.array([[cell[name] for name in _SHAPE] for cell in cells])
    middle = np.median(values, axis=0)
    spread = 1.5 * np.median(np.abs(values - middle), axis=0)
    spread = np.maximum(spread, [0.02, 0.1, 0.002])
    good = np.all(np.abs(values - middle) < 3.*spread, axis=1)
    if not good.any():
        return dict(zip(_SHAPE, middle.tolist(), strict=True))
    weight, total = np.zeros((3, 3)), np.zeros(3)
    floor = np.diag([0.01, 0.05, 0.001])**2     # what the noise leaves out
    for value, cell in zip(values[good],
                           (c for c, g in zip(cells, good, strict=True) if g),
                           strict=True):
        covariance = np.array([[cell['covariance'][a][b] for b in _SHAPE]
                               for a in _SHAPE])
        inverse = np.linalg.inv(covariance + floor)
        weight += inverse
        total += inverse @ value
    shape = np.linalg.solve(weight, total)
    return dict(zip(_SHAPE, shape.tolist(), strict=True))


def _expected(tracks: dict[int, list[dict]],
              count: int) -> dict[int, list[dict]]:
    '''What to fit in each image: the cells, their shapes and their poses.

    A cell that was missed between two images is where a straight line puts it.
    '''
    wanted: dict[int, list[dict]] = {}
    for particle, cells in tracks.items():
        shape = _shape(cells)
        frames = [cell['frame'] for cell in cells]
        for frame in range(frames[0], frames[-1] + 1):
            n = int(np.searchsorted(frames, frame))
            pose = {name: cells[n][name] for name in _POSE}
            if frames[n] != frame:
                part = (frame - frames[n-1]) / (frames[n] - frames[n-1])
                for name in ('x_p', 'y_p', 'z_p'):
                    pose[name] = (part * cells[n][name]
                                  + (1. - part) * cells[n-1][name])
            wanted.setdefault(frame, []).append(
                {'particle': particle,
                 'missed': frames[n] != frame,
                 **pose,
                 **shape})
    return wanted


def _refit(job: tuple[CellAnalyzer, int, Source, list[dict]]) -> list[dict]:
    '''The poses of the cells of an image, with their shapes held.'''
    tracker, frame, source, wanted = job
    if not wanted or tracker.spherical is None:
        return []
    image = tracker.read(source)
    rows = []
    painter = FastCapsuleEstimator(tracker.instrument)
    # each cell is fitted to what the others leave
    known = {'spherical': tracker.spherical}
    patterns = [painter.hologram({**cell, **known}, image.shape) - 1.
                for cell in wanted]
    rest = image - np.sum(patterns, axis=0)
    for cell, pattern in zip(wanted, patterns, strict=True):
        shape = {name: cell[name] for name in _SHAPE}
        estimator = FastCapsuleEstimator(tracker.instrument,
                                         tracker.spherical,
                                         shape)
        try:
            fit = estimator.estimate(rest + pattern,
                                     (cell['x_p'], cell['y_p']),
                                     cell,
                                     search=cell['missed'])
        except ValueError:                  # at the edge of the image
            continue
        values = _numbers(fit)
        if (tracker._plausible(values)
                and tracker._distance(values, cell) < 2.):
            rows.append({'frame': frame,
                         'particle': cell['particle'],
                         **values,
                         'mirror': fit.attrs['mirror']})
    return rows


def _signs(track: list[dict]) -> list[dict]:
    '''The track with the most likely sequence of signs of the tilts.

    An image alone may not tell the sign, but a cell does not flip from one
    image to the next.  Costs are in units of twice a log-likelihood.
    '''
    options = [[row, {**row,
                      **{name: row['mirror'][name] for name in _POSE},
                      'dchi2': -row['dchi2']}] for row in track]
    axes = np.array([[director(pose['theta'], pose['phi']) for pose in pair]
                     for pair in options])
    # noise that pixels share makes the evidence look stronger than it is
    evidence = np.array([[0., max(row['dchi2'], 0.) / 5.] for row in track])
    cost, back = evidence[0], []
    for n in range(1, len(track)):
        angles = np.arccos(np.clip(np.abs(axes[n-1] @ axes[n].T), 0., 1.))
        gap = track[n]['frame'] - track[n-1]['frame']
        total = cost[:, None] + (angles / 0.3)**2 / gap
        back.append(np.argmin(total, axis=0))
        cost = total.min(axis=0) + evidence[n]
    choice = [int(np.argmin(cost))]
    for best in reversed(back):
        choice.append(int(best[choice[-1]]))
    return [pair[n] for pair, n in zip(options, reversed(choice), strict=True)]
