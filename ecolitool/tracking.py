'''The tracking of a cell through a sequence of images, which runs in a
thread.'''

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
import threading

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from pylorenzmie.analysis.CapsuleEstimator import POSE, SHAPE, number
from pylorenzmie.analysis.CapsuleTracker import CapsuleTracker, TrackedFrame
from pylorenzmie.ecolitool.tasks import REDCHI_LIMIT
from pylorenzmie.lib.lmtypes import Property
from pylorenzmie.lmtool.background import Background
from pylorenzmie.lmtool.tasks import Cancelled
from pylorenzmie.theory import Instrument
from pylorenzmie.utilities import imread

#: The optics that a track holds fixed, and that are saved with it.
OPTICS = ('wavelength', 'magnification', 'n_m', 'noise', 'polarization')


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
    '''

    files: tuple[str, ...]
    first: int
    properties: Mapping[str, Property]
    background: Background
    radius: int
    progress: Callable[[int], None] | None = None


def run_capsule_track(request: TrackRequest,
                      cancel: threading.Event) -> pd.DataFrame:
    '''Follow a cell through images, forward and backward from one of them.

    The shape of the cell and the optics are held fixed, and the pose is
    fitted in each image
    (:meth:`~pylorenzmie.analysis.CapsuleTracker.CapsuleTracker.follow`).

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
    instrument = Instrument()
    instrument.properties = {name: values[name] for name in OPTICS}
    tracker = CapsuleTracker(instrument=instrument,
                             shape={name: values[name] for name in SHAPE},
                             spherical=values['spherical'])
    unread: list[str] = []

    def images(indexes: Sequence[int]) -> Iterator[NDArray[np.floating]]:
        for index in indexes:
            if cancel.is_set():
                return
            raw = imread(request.files[index])
            if raw is None:
                unread.append(request.files[index])
                return
            image, _ = request.background.normalize(raw)
            saturated = request.background.saturated(raw)
            if saturated is not None:
                image = np.where(saturated, np.nan, image)
            yield image

    found: dict[int, TrackedFrame] = {}
    start = {name: values[name] for name in POSE}
    forward = range(request.first, len(request.files))
    backward = range(request.first, -1, -1)
    for indexes in (forward, backward):
        if len(indexes) < 2 and found:
            continue
        frames = tracker.follow(images(indexes), start, request.radius)
        for index, frame in zip(indexes, frames, strict=False):
            found.setdefault(index, frame)
            if request.progress is not None:
                request.progress(len(found))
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
