'''The tracking of a cell through a sequence of images, and the fit of its
shape to several of them, which run in a thread.'''

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
import re
import threading

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from pylorenzmie.analysis.CapsuleEstimator import POSE, SHAPE, number
from pylorenzmie.analysis.CapsuleTracker import (CapsuleTracker,
                                                 TrackedFrame,
                                                 region)
from pylorenzmie.analysis.CellAnalyzer import CellAnalyzer, Source
from pylorenzmie.analysis.FastCapsuleEstimator import FastCapsuleEstimator
from pylorenzmie.ecolitool.tasks import REDCHI_LIMIT
from pylorenzmie.lib.lmtypes import Property
from pylorenzmie.lmtool.background import Background
from pylorenzmie.lmtool.tasks import Cancelled
from pylorenzmie.theory import Instrument
from pylorenzmie.theory.Spherocylinder import director
from pylorenzmie.utilities import imread

#: The optics that a track holds fixed, and that are saved with it.
OPTICS = ('wavelength', 'magnification', 'n_m', 'noise', 'polarization')

#: Number of images that a shape is fitted to, at most.
MAX_IMAGES = 6


def in_order(files: Sequence[str]) -> list[str]:
    '''Sort the names of files as a person would: 9 comes before 10.

    Parameters
    ----------
    files : sequence of str
        Names of files.

    Returns
    -------
    files : list[str]
        The names, with the numbers in them in numerical order.
    '''
    def key(name: str) -> list[tuple[int, int, str]]:
        return [(0, int(part), '') if part.isdecimal() else (1, 0, part)
                for part in re.split(r'(\d+)', name) if part]

    return sorted(files, key=key)


def read_image(name: str | Path,
               background: Background) -> NDArray[np.floating] | None:
    '''A normalized image, with NaN where it is saturated.

    Parameters
    ----------
    name : str or pathlib.Path
        The file.
    background : Background
        What the image is divided by.

    Returns
    -------
    image : numpy.ndarray or None
        None if the file cannot be read.
    '''
    raw = imread(name)
    if raw is None:
        return None
    image, _ = background.normalize(raw)
    saturated = background.saturated(raw)
    if saturated is not None:
        image = np.where(saturated, np.nan, image)
    return image


@dataclass(frozen=True)
class TrackRequest:
    '''A cell to follow, and the images to follow it through.

    Parameters
    ----------
    files : tuple[str, ...]
        The images, in the order in which they were recorded.
    first : int
        Index of the image in which the cell is known.
    properties : Mapping
        The parameters of the cell in that image, and of the microscope.
    background : Background
        What the images are divided by.  It belongs to the request.
    radius : int
        Half the side of the region that is fitted, in pixels.
    progress : callable, optional
        Called in the thread of the task with the number of images that are
        done.  Default: none.
    fixed : tuple[str, ...], optional
        Parameters that a fit of the shape leaves alone.  Default: none.
    '''

    files: tuple[str, ...]
    first: int
    properties: Mapping[str, Property]
    background: Background
    radius: int
    progress: Callable[[int], None] | None = None
    fixed: tuple[str, ...] = ()

    def read(self, index: int) -> NDArray[np.floating] | None:
        '''The normalized image, with NaN where it is saturated.

        Parameters
        ----------
        index : int
            Index of the image in the sequence.

        Returns
        -------
        image : numpy.ndarray or None
            None if the file cannot be read.
        '''
        return read_image(self.files[index], self.background)

    def tracker(self) -> CapsuleTracker:
        '''A tracker with the shape and the optics of the request.'''
        values = {name: number(self.properties[name])
                  for name in (*SHAPE, *OPTICS, 'spherical')}
        instrument = Instrument()
        instrument.properties = {name: values[name] for name in OPTICS}
        return CapsuleTracker(instrument=instrument,
                              shape={name: values[name] for name in SHAPE},
                              spherical=values['spherical'])


def run_capsule_track(request: TrackRequest,
                      cancel: threading.Event) -> pd.DataFrame:
    '''Follow a cell through images, forward and backward from one of them.

    The shape of the cell and the optics are held fixed, and the pose is
    fitted in each image (``FastCapsuleEstimator.follow``).  The model of the
    window then gives the reduced chi-squared of each.

    Parameters
    ----------
    request : TrackRequest
        The cell and the images.
    cancel : threading.Event
        Set to stop.  The images that are done are kept.

    Returns
    -------
    track : pandas.DataFrame
        One row for each image in which the cell was followed, with the
        index of the image as its index: ``file``, the pose, ``redchi`` and
        ``dchi2`` (evidence for the sign of the tilt).  Its ``attrs`` hold
        ``metadata`` (what was held fixed) and, if there is something to
        say, ``warning``.

    Raises
    ------
    Cancelled
        If ``cancel`` is set before an image is done.
    '''
    values = {name: number(value)
              for name, value in request.properties.items()}
    tracker = request.tracker()
    estimator = FastCapsuleEstimator(tracker.instrument,
                                     spherical=tracker.spherical,
                                     shape=tracker.shape)
    unread: list[str] = []
    failed: list[str] = []

    shown: list[NDArray[np.floating]] = []      # the image that is fitted

    def images(indexes: Sequence[int]) -> Iterator[NDArray[np.floating]]:
        for index in indexes:
            if cancel.is_set():
                return
            image = request.read(index)
            if image is None:
                unread.append(request.files[index])
                return
            shown[:] = [image]
            yield image

    found: dict[int, TrackedFrame] = {}
    start = {name: values[name] for name in POSE}
    forward = range(request.first, len(request.files))
    backward = range(request.first, -1, -1)
    for indexes in (forward, backward):
        if len(indexes) < 2 and found:
            continue
        fits = estimator.follow(images(indexes), start)
        try:
            for index, fit in zip(indexes, fits, strict=False):
                if index not in found:
                    pose = {name: number(fit[name]) for name in POSE}
                    found[index] = TrackedFrame(
                        pose,
                        tracker.score(shown[0], pose, request.radius),
                        dchi2=number(fit['dchi2']))
                if request.progress is not None:
                    request.progress(len(found))
        except ValueError as error:     # such as an image that is blank
            if not found:
                raise
            failed.append(str(error))
    if not found and cancel.is_set():
        raise Cancelled
    if not found:
        raise ValueError('the cell is not in the first image'
                         if not unread else f'could not read {unread[0]}')
    order = sorted(found)
    track = pd.DataFrame(
        [{'file': Path(request.files[index]).name,
          **found[index].pose,
          'redchi': found[index].redchi,
          'dchi2': found[index].dchi2} for index in order],
        index=pd.Index(order, name='frame'))
    held = (*SHAPE, *OPTICS, 'spherical')
    track.attrs['metadata'] = {**{name: values[name] for name in held},
                               'radius': request.radius,
                               'datafile': request.files[request.first]}
    messages = []
    if unread:
        messages.append(f'Could not read {Path(unread[0]).name}')
    elif failed:
        messages.append(f'The track ended early: {failed[0]}')
    elif len(track) < len(request.files) and not cancel.is_set():
        messages.append('The cell left the image')
    poor = int(np.sum(~(track['redchi'].to_numpy() < REDCHI_LIMIT)))
    if poor:
        messages.append(f'The fit is poor (reduced χ² of {REDCHI_LIMIT:g} or '
                        f'more) in {poor} of {len(track)} images: check that '
                        'the path follows one cell')
    if messages:
        track.attrs['warning'] = '.  '.join(messages)
    return track


@dataclass
class FileTracker(CellAnalyzer):
    '''An analyzer of all cells that reads files as the window does.

    Parameters
    ----------
    background : Background
        What the images are divided by, in place of ``normalizer``.
    **kwargs
        See :class:`~pylorenzmie.analysis.CellAnalyzer.CellAnalyzer`.
    '''

    background: Background = field(default_factory=Background)

    def read(self, image: Source) -> NDArray[np.floating]:
        if not isinstance(image, str | Path):
            return super().read(image)
        data = read_image(image, self.background)
        if data is None:
            raise OSError(f'could not read {Path(image).name}')
        return data


def run_track_all(request: TrackRequest,
                  cancel: threading.Event) -> pd.DataFrame:
    '''Find and follow every cell in the images of a request.

    Nothing about the cells has to be known.  The spherical aberration is
    measured, unless it is one of the parameters that the request holds fixed.

    Parameters
    ----------
    request : TrackRequest
        The images, the optics and the background.  ``progress`` is called
        with the percentage that is done.
    cancel : threading.Event
        Set to stop.  Nothing is kept, because the cells get their shapes and
        final poses last.

    Returns
    -------
    tracks : pandas.DataFrame
        The table of the ``analyze`` of a ``CellAnalyzer``, with the name of
        the ``file`` of each row.  Its ``attrs`` hold ``metadata``, the optics
        and the aberration.

    Raises
    ------
    Cancelled
        If ``cancel`` is set before it is done.
    '''
    def progress(done: int, total: int) -> None:
        if cancel.is_set():
            raise Cancelled
        if request.progress is not None:
            request.progress(100 * done // total)

    values = {name: number(request.properties[name])
              for name in (*OPTICS, 'spherical')}
    instrument = Instrument()
    instrument.properties = {name: values[name] for name in OPTICS}
    tracker = FileTracker(instrument,
                          (values['spherical']
                           if 'spherical' in request.fixed else None),
                          background=request.background,
                          progress=progress)
    tracks = tracker.analyze(request.files)
    values['spherical'] = float(tracks.attrs['spherical'])
    names = np.array([Path(name).name for name in request.files], dtype=object)
    tracks.insert(1, 'file', names[tracks['frame'].to_numpy(dtype=int)])
    tracks.attrs = {'metadata': {**values,
                                 'datafile': request.files[request.first]}}
    return tracks


def choose(track: pd.DataFrame, count: int = MAX_IMAGES) -> list[int]:
    '''Choose images in which the orientations of the cell differ.

    The first is the one that is fitted best, and each of the others is the
    one whose axis is farthest from those that have been chosen.  Images
    that are fitted much worse than most are left out.

    Parameters
    ----------
    track : pandas.DataFrame
        The track of the cell (:func:`run_capsule_track`).
    count : int, optional
        Number of images, at most.  Default: :data:`MAX_IMAGES`.

    Returns
    -------
    images : list[int]
        Values of the index of the track, in ascending order.
    '''
    redchi = track['redchi'].to_numpy(dtype=float)
    usable = np.flatnonzero(redchi <= 1.5 * np.nanmedian(redchi))
    axes = np.array([director(theta, phi) for theta, phi in
                     track[['theta', 'phi']].to_numpy(dtype=float)[usable]])
    if len(usable) == 0:
        return []
    chosen = [int(np.argmin(redchi[usable]))]
    while len(chosen) < min(count, len(usable)):
        # an axis has no sense: the cosine of the angle is a magnitude
        nearest = np.max(np.abs(axes @ axes[chosen].T), axis=1)
        nearest[chosen] = np.inf
        chosen.append(int(np.argmin(nearest)))
    return sorted(int(track.index[usable[place]]) for place in chosen)


@dataclass(frozen=True)
class Refinement:
    '''A shape that fits several images, and the track that it gives.

    Parameters
    ----------
    request : TrackRequest
        The request with the new shape, and the new pose of the cell in its
        first image.
    track : pandas.DataFrame
        The track of the cell with that shape.
    images : list[int]
        The images that the shape was fitted to.
    before, after : float
        Mean reduced chi-squared of the images that both tracks have, with
        the old shape and with the new one.
    '''

    request: TrackRequest
    track: pd.DataFrame
    images: list[int]
    before: float
    after: float


def run_refine_shape(work: tuple[TrackRequest, pd.DataFrame],
                     cancel: threading.Event) -> Refinement:
    '''Fit one shape to several images of a track, and track the cell again.

    Parameters
    ----------
    work : tuple[TrackRequest, pandas.DataFrame]
        A request, and the track that it gave.
    cancel : threading.Event
        Set to stop.

    Returns
    -------
    refinement : Refinement
        The new shape and the new track.

    Raises
    ------
    Cancelled
        If ``cancel`` is set before it is done.
    ValueError
        If fewer than two images can be used.
    '''
    def check() -> None:
        if cancel.is_set():
            raise Cancelled

    request, track = work
    holograms, poses, images = [], [], []
    for index in choose(track):
        check()
        image = request.read(index)
        if image is None:
            continue
        pose = {name: number(track.loc[index, name]) for name in POSE}
        holograms.append(region(image, pose, request.radius))
        poses.append(pose)
        images.append(index)
    if len(images) < 2:
        raise ValueError('it needs two images that are fitted well')
    tracker = request.tracker()
    tracker.check = check
    shape, _, _ = tracker.joint_shape(
        holograms,
        poses,
        free=[name for name in SHAPE if name not in request.fixed])
    first = {name: number(track.loc[request.first, name]) for name in POSE}
    request = replace(request,
                      properties={**request.properties, **first, **shape})
    new = run_capsule_track(request, cancel)
    check()
    both = track.index.intersection(new.index)
    pose = {name: number(new.loc[request.first, name]) for name in POSE}
    return Refinement(
        replace(request, properties={**request.properties, **pose}),
        new,
        images,
        float(np.mean(track.loc[both, 'redchi'].to_numpy(dtype=float))),
        float(np.mean(new.loc[both, 'redchi'].to_numpy(dtype=float))))
