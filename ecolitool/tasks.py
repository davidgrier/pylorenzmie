'''The estimate of ecolitool, which runs in a thread.'''

from collections.abc import Callable
import threading
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from pylorenzmie.analysis.CapsuleEstimator import (POSE,
                                                   SHAPE,
                                                   number,
                                                   subset_optimizer)
from pylorenzmie.analysis.CapsuleTracker import CapsuleTracker, region
from pylorenzmie.analysis.FastCapsuleEstimator import FastCapsuleEstimator
from pylorenzmie.analysis.Hologram import Hologram
from pylorenzmie.lmtool.tasks import Cancelled, Snapshot
from pylorenzmie.theory import Instrument
from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
    AberratedTMatrixLorenzMie)
from pylorenzmie.theory.Sphere import ModelDomainError
from pylorenzmie.theory.Spherocylinder import canonical

#: Evidence for the sign of the tilt (chi-squared of the mirror state minus
#: that of the fit) below which the sign is not determined.  It is larger than
#: the 20 or so that independent pixels need, because neighboring pixels share
#: noise (see DECISIONS.md).
SIGN_EVIDENCE = 60.

#: Reduced chi-squared above which the fit is not to be trusted.  A fit of
#: noise alone gives 1, and a cell that the model describes well, 1.1 or so.
REDCHI_LIMIT = 2.

#: Number of pixels that a fit with the full model uses in an estimate.
POLISH_PIXELS = 3000

#: The polish starts again from where it stops while its reduced chi-squared
#: is above this, up to POLISH_STARTS times: it can stall at a wrong size with
#: a value that is not yet poor.
POLISHED = 1.2
POLISH_STARTS = 4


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


def _polish(tracker: CapsuleTracker,
            hologram: Hologram,
            start: dict[str, float],
            free: list[str],
            check: Callable[[], None]) -> tuple[dict[str, float], float]:
    '''Fit all of the parameters with the model of the window.

    For a cell that the fast fit does not describe well, such as one that is
    steep and near the focal plane.  The start is close, so it takes seconds.
    '''
    class Checked(AberratedTMatrixLorenzMie):

        def hologram(self, **kwargs: Any) -> Any:
            check()
            return super().hologram(**kwargs)

    model = Checked(coordinates=hologram.flat_coordinates,
                    instrument=tracker.instrument,
                    spherical=tracker.spherical)
    model.properties = {name: start[name] for name in (*POSE, *SHAPE)}
    redchi = np.inf
    try:
        optimizer = subset_optimizer(model,
                                     free,
                                     np.array(hologram.excluded, dtype=bool),
                                     min(1., POLISH_PIXELS
                                         / hologram.data.size))
        # length, tilt and height trade along a narrow valley, where
        # scipy's 'lm' stalls more often
        optimizer.settings['method'] = 'broyden'
        for _ in range(POLISH_STARTS):
            # the order that serves the start can be too low for the cell,
            # and a fit then settles at a wrong size
            model.fix_order()
            redchi = number(optimizer.optimize(hologram)['redchi'])
            if redchi < POLISHED:
                break
    except ModelDomainError:
        return start, np.inf
    values = {name: number(model.properties[name]) for name in free}
    values['theta'], values['phi'] = canonical(values['theta'], values['phi'])
    return values, redchi


def run_capsule_estimate(snapshot: Snapshot,
                         cancel: threading.Event,
                         image: NDArray[np.floating] | None = None
                         ) -> pd.Series:
    '''Fit the cell of a snapshot with a spherocylinder.

    :class:`~pylorenzmie.analysis.FastCapsuleEstimator` fits the position, the
    orientation, the shape and the spherical aberration, except for what the
    snapshot holds fixed of the last two.  It takes about a second.  The model
    of the window then gives the reduced chi-squared of the result, and is
    fitted from there, which takes some seconds more, only if that is poor.

    Parameters
    ----------
    snapshot : Snapshot
        The state of the session and the hologram of the region.
    cancel : threading.Event
        Set to stop the estimate.
    image : numpy.ndarray, optional
        The whole normalized image, NaN where it is not usable.  The light at
        large angles, which tells the size of a cell, can land outside of the
        region.  Default: the region alone.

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
    corner = np.zeros(2)
    if image is None:
        corner = snapshot.coordinates[:, 0, 0]
        image = np.where(False if snapshot.saturated is None
                         else snapshot.saturated,
                         np.nan,
                         snapshot.data)
    held = {name: number(properties[name]) for name in (*SHAPE, 'spherical')
            if name in snapshot.fixed}
    spherical = held.pop('spherical', None)
    estimator = FastCapsuleEstimator(instrument,
                                     spherical=spherical,
                                     shape=held,
                                     check=check)
    center = (number(properties['x_p']) - corner[0],
              number(properties['y_p']) - corner[1])
    fit = estimator.estimate(image, center)
    best, mirror = fit.to_dict(), dict(fit.attrs['mirror'])
    check()
    names = (*POSE, *SHAPE, 'spherical')
    tracker = CapsuleTracker(instrument=instrument,
                             shape={name: best[name] for name in SHAPE},
                             spherical=best['spherical'])
    radius = max(snapshot.data.shape) // 2
    redchi = tracker.score(image, best, radius)
    if not redchi < REDCHI_LIMIT:
        free = [name for name in names
                if name not in held and (name != 'spherical'
                                         or spherical is None)]
        polished, better = _polish(tracker,
                                   region(image, best, radius),
                                   best,
                                   free,
                                   check)
        if better < redchi:
            best.update(polished)
            redchi = better
    for values in (best, mirror):
        values['x_p'] += corner[0]
        values['y_p'] += corner[1]
    estimate = pd.Series({name: best[name] for name in names})
    estimate.attrs['redchi'] = redchi
    estimate.attrs['dchi2'] = best['dchi2']
    estimate.attrs['mirror'] = mirror
    messages = problems(redchi, best['dchi2'])
    if messages:
        estimate.attrs['warning'] = '.  '.join(messages)
    return estimate
