'''The estimate of ecolitool, which runs in a thread.'''

from collections.abc import Callable
import threading

import pandas as pd

from pylorenzmie.analysis.CapsuleEstimator import CapsuleEstimator, number
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.lmtool.tasks import Cancelled, Snapshot
from pylorenzmie.theory import Instrument
from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
    AberratedTMatrixLorenzMie)

#: Evidence for the sign of the tilt (chi-squared of the mirror state minus
#: that of the fit) below which the sign is not determined.  It is larger than
#: the 20 or so that independent pixels need, because neighboring pixels share
#: noise (see DECISIONS.md).
SIGN_EVIDENCE = 60.

#: Reduced chi-squared above which the fit is not to be trusted.  A fit of
#: noise alone gives 1, and a cell that the model describes well, 1.1 or so.
REDCHI_LIMIT = 2.


def problems(redchi: float, dchi2: float) -> list[str]:
    '''Say what is wrong with an estimate, if anything.

    Parameters
    ----------
    redchi : float
        Reduced chi-squared of the fit.
    dchi2 : float
        Evidence for the sign of the tilt.

    Returns
    -------
    messages : list[str]
        One sentence for each problem; empty for a fit that looks right.
    '''
    messages = []
    if not redchi < REDCHI_LIMIT:
        messages.append(
            f'The fit is poor (reduced χ² = {redchi:.1f}): check that the '
            'region is on a cell, and try another candidate')
    if dchi2 < SIGN_EVIDENCE:
        messages.append(
            f'The sign of the tilt is not determined (Δχ² = '
            f'{dchi2:.0f}): Flip Tilt tries the other')
    return messages


def run_capsule_estimate(snapshot: Snapshot,
                         cancel: threading.Event,
                         progress: Callable[[str], None] | None = None
                         ) -> pd.Series:
    '''Fit the cell of a snapshot with a spherocylinder, in stages.

    The estimate is the whole staged fit of
    :class:`~pylorenzmie.analysis.CapsuleEstimator.CapsuleEstimator`: the
    position, the shape and the orientation, which takes 10 to 60 s, and the
    spherical aberration unless the snapshot holds it fixed.

    Parameters
    ----------
    snapshot : Snapshot
        The state of the session and the hologram of the region.
    cancel : threading.Event
        Set to stop the estimate.
    progress : callable, optional
        Called in the thread of the task with a description of each step.
        Default: none.

    Returns
    -------
    estimate : pandas.Series
        The properties of the best fit.  Its ``attrs`` hold ``redchi``
        (reduced chi-squared), ``dchi2`` (evidence for the sign of the
        tilt), ``mirror`` (the properties of the fit with the opposite
        tilt) and, if the fit is poor or the sign is not determined,
        ``warning``.

    Raises
    ------
    Cancelled
        If ``cancel`` is set before the estimate is done.
    '''
    def check() -> None:
        if cancel.is_set():
            raise Cancelled

    check()
    properties = snapshot.properties
    instrument = Instrument()
    instrument.properties = {name: number(properties[name])
                             for name in ('wavelength',
                                          'magnification',
                                          'n_m',
                                          'noise',
                                          'polarization')}
    hologram = Hologram.from_coordinates(snapshot.data,
                                         snapshot.coordinates,
                                         snapshot.saturated)
    model = AberratedTMatrixLorenzMie(
        instrument=instrument,
        spherical=number(properties['spherical']))
    vary = () if 'spherical' in snapshot.fixed else ('spherical',)
    estimator = CapsuleEstimator(model=model,
                                 vary=vary,
                                 check=check,
                                 progress=progress)
    estimator.center = (number(properties['x_p']),
                        number(properties['y_p']))
    estimator.exclude = hologram.excluded
    estimate = estimator.estimate(hologram)
    result = estimator.result
    assert result is not None
    estimate.attrs['redchi'] = result.best.redchi
    estimate.attrs['dchi2'] = result.dchi2
    estimate.attrs['mirror'] = dict(result.mirror.params)
    messages = problems(result.best.redchi, result.dchi2)
    if messages:
        estimate.attrs['warning'] = '.  '.join(messages)
    return estimate
