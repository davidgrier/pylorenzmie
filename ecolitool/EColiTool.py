'''The main window of ecolitool.'''

from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from qtpy.QtCore import Signal, Slot
from qtpy.QtGui import QAction
from qtpy.QtWidgets import QFileDialog, QMessageBox
import pyqtgraph as pg

from pylorenzmie.analysis.CellLocalizer import CellLocalizer
from pylorenzmie.ecolitool.EColiWidget import EColiWidget
from pylorenzmie.ecolitool.tasks import run_capsule_estimate
from pylorenzmie.ecolitool.tracking import (TrackRequest, in_order,
                                            run_capsule_track)
from pylorenzmie.lmtool.LMTool import LMTool, logger
from pylorenzmie.lmtool.ParticleTable import ParticleTable
from pylorenzmie.lmtool.results import save_results
from pylorenzmie.lmtool.tasks import Task

#: The parameters of the position and the orientation of a cell.
POSE = ('x_p', 'y_p', 'z_p', 'theta', 'phi')

#: Number of points of each cap of the outline of a cell.
_CAP = 25


def outline(x_p: float,
            y_p: float,
            a_p: float,
            l_p: float,
            theta: float,
            phi: float,
            magnification: float) -> tuple[np.ndarray, np.ndarray]:
    '''The shadow of a cell on the image: a stadium.

    The projection of a spherocylinder on the imaging plane is the convex
    hull of the circles that its two caps project to, a rectangle with a
    semicircle at each end.

    Parameters
    ----------
    x_p, y_p : float
        Center of the cell, in pixels.
    a_p, l_p : float
        Radius and straight length of the cell, in μm.
    theta, phi : float
        Orientation of the cell, in radians.
    magnification : float
        Size of a pixel, in μm.

    Returns
    -------
    x, y : numpy.ndarray
        The closed outline, in pixels.
    '''
    radius = a_p / magnification
    reach = 0.5 * l_p * np.cos(theta) / magnification
    along = np.array([np.cos(phi), np.sin(phi)])
    across = np.array([-along[1], along[0]])
    t = np.linspace(-np.pi / 2., np.pi / 2., _CAP)
    cap = (np.outer(np.cos(t), along) + np.outer(np.sin(t), across)) * radius
    center = np.array([x_p, y_p])
    ends = np.vstack([center + reach * along + cap,
                      center - reach * along - cap])
    ends = np.vstack([ends, ends[:1]])
    return ends[:, 0], ends[:, 1]


class EColiTable(ParticleTable):
    '''The table of the cells in an image: where, and the shape and the
    orientation that an estimate gave.'''

    COLUMNS = ('', 'x_p', 'y_p', 'source', 'status', 'z_p', 'l_p', 'a_p',
               'n_p', 'theta', 'phi', 'chi2')
    ESTIMATED = ('x_p', 'y_p', 'z_p', 'a_p', 'l_p', 'n_p', 'theta', 'phi')


class EColiTool(LMTool):
    '''Fit holograms of rod-like cells, such as E. coli.

    The window of :class:`~pylorenzmie.lmtool.LMTool.LMTool` with the model
    of a :class:`~pylorenzmie.theory.Spherocylinder.Spherocylinder`.  Estimate
    runs the staged fit of
    :class:`~pylorenzmie.analysis.CapsuleEstimator.CapsuleEstimator`, which
    takes several seconds, and reports how well the sign of the tilt of the
    cell is determined: a cell tilted toward the camera and one tilted away
    make nearly the same hologram.  Flip Tilt swaps the pose for the one of
    the other sign, so that a fit can be compared.  Track Cell follows the
    cell through a sequence of images.

    Parameters
    ----------
    controls : type[EColiWidget], optional
        Panel of parameters.
        Default: :class:`~pylorenzmie.ecolitool.EColiWidget.EColiWidget`.
    *args, **kwargs
        See :class:`~pylorenzmie.lmtool.LMTool.LMTool`.
    '''

    tableClass = EColiTable
    localizerClass = CellLocalizer
    # neighboring pixels of the holograms of cells share noise, and the
    # fringes of a cell are weak enough not to be taken for it
    NOISE_SEPARATION = 3

    # the last estimate of the noise, or None
    _measuredNoise: float | None = None

    # the pose that Flip Tilt gives back, or None; set by an estimate
    _mirror: dict[str, float] | None = None

    actionFlipTilt: QAction
    actionTrack: QAction
    actionSaveTrack: QAction

    #: Emitted by the thread of a tracking with the number of images done.
    tracked = Signal(int)

    # the path of the cell that was tracked last, or None
    _track: pd.DataFrame | None = None
    _trackSaved = True
    _trackLength = 0        # number of images of the sequence

    def __init__(self,
                 controls: type[EColiWidget] = EColiWidget,
                 *args: Any,
                 **kwargs: Any) -> None:
        super().__init__(controls, *args, **kwargs)
        self._handlers[Task.TRACK] = self._onTracked
        self.setWindowTitle('ecolitool')

    def _setupParticles(self) -> None:
        super()._setupParticles()
        # CATCH knows spheres
        self.actionCATCH.setChecked(False)
        self.actionCATCH.setEnabled(False)
        self.actionCATCH.setVisible(False)
        # the radial profile of a cell is not symmetric, and the curve of
        # the model is a cut along one line: they would never agree.  The
        # widget stays, for the code of LMTool that feeds it, without a tab.
        self.tabs.removeTab(self.tabs.indexOf(self.profileWidget))
        self.actionFlipTilt = QAction('Flip Tilt', self)
        self.actionFlipTilt.setShortcut('Ctrl+T')
        self.actionFlipTilt.setToolTip(
            'Swap the orientation for the one with the opposite tilt')
        self.actionFlipTilt.setStatusTip(self.actionFlipTilt.toolTip())
        self.actionFlipTilt.triggered.connect(self.flipTilt)
        self.menuParticles.addSeparator()
        self.menuParticles.addAction(self.actionFlipTilt)
        self.actionTrack = QAction('Track Cell ...', self)
        self.actionTrack.setShortcut('Ctrl+Shift+T')
        self.actionTrack.setToolTip(
            'Follow the cell through a sequence of images')
        self.actionTrack.setStatusTip(self.actionTrack.toolTip())
        self.actionTrack.triggered.connect(self.trackCell)
        self.actionSaveTrack = QAction('Save Track ...', self)
        self.actionSaveTrack.setEnabled(False)
        self.actionSaveTrack.triggered.connect(self.saveTrack)
        self.menuParticles.addSeparator()
        self.menuParticles.addAction(self.actionTrack)
        self.menuParticles.addAction(self.actionSaveTrack)
        self.tracked.connect(self._showProgress)
        self.path = pg.PlotCurveItem(pen=pg.mkPen('c', width=2))
        cast(Any, self.path).setParentItem(self.imageWidget.image)
        # the shadow of the cell on the image, where the model has it
        self.outline = pg.PlotCurveItem(pen=pg.mkPen('y', width=2))
        # the stubs of pyqtgraph type the parent as a curve
        cast(Any, self.outline).setParentItem(self.imageWidget.image)
        self.session.parametersChanged.connect(self._drawOutline)
        self._drawOutline()

    @Slot()
    def _drawOutline(self) -> None:
        '''Draw the shadow of the cell of the session on the image.'''
        values = self.session.properties
        x, y = outline(values['x_p'],
                       values['y_p'],
                       values['a_p'],
                       values['l_p'],
                       values['theta'],
                       values['phi'],
                       values['magnification'])
        self.outline.setData(x, y)

    @property
    def useCATCH(self) -> bool:
        '''CATCH is never used, because it finds and measures spheres.'''
        return False

    def _setNoise(self, image: NDArray[np.floating]) -> bool:
        done = super()._setNoise(image)
        if done:
            self._measuredNoise = self.session.get('noise')
        return done

    @Slot()
    def estimate(self) -> None:
        '''Fit the cell in the region with a spherocylinder.

        The noise is first estimated from the region, because it varies
        across an image that is not evenly illuminated.  A noise that the
        user has set stays.
        '''
        if (self.data is not None and not self.tasks.busy
                and self.session.get('noise') == self._measuredNoise):
            self._setNoise(self.crop()[0])
        super().estimate()

    def estimateTask(self) -> Any:
        '''The staged fit of a cell.'''
        return run_capsule_estimate

    def _onEstimated(self, result: pd.Series) -> None:
        super()._onEstimated(result)
        # it belongs to the microscope and not to the cell, so the table of
        # the cells does not have it
        if 'spherical' in result and 'spherical' not in self.session.fixed:
            if self._pre_estimate is not None:
                self._pre_estimate['spherical'] = self.session.get('spherical')
            self.session.set('spherical', float(result.to_dict()['spherical']))
        self._mirror = result.attrs.get('mirror')
        if 'dchi2' in result.attrs:
            self._say(f'Estimate: reduced χ² = '
                      f'{result.attrs["redchi"]:.2f}, tilt evidence '
                      f'Δχ² = {result.attrs["dchi2"]:.0f}',
                      8000)

    def _isHere(self, pose: dict[str, float]) -> bool:
        '''Whether a pose is of the cell that the region is on.'''
        distance = np.hypot(pose['x_p'] - self.session.get('x_p'),
                            pose['y_p'] - self.session.get('y_p'))
        return bool(distance <= self.PARTICLE_TOLERANCE)

    def restart(self) -> None:
        self._mirror = None         # it is of a cell of the last image
        self._setTrack(None)
        super().restart()

    @Slot()
    def flipTilt(self) -> None:
        '''Swap the orientation for the one with the opposite tilt.

        After an estimate, the other pose is the fit of the mirror state
        with the shape of the best fit.  The pose that is replaced is kept,
        so that the action swaps back.  Without an estimate, or after the
        pose has been swapped, the tilt changes sign and the rest stays,
        which Optimize then refines.
        '''
        current = {name: self.session.get(name) for name in POSE}
        if self._mirror is not None and self._isHere(self._mirror):
            other = {name: self._mirror[name] for name in POSE}
        else:
            other = dict(current, theta=-current['theta'])
        fixed = self.session.fixed
        self.session.update({name: value for name, value in other.items()
                             if name not in fixed})
        self._mirror = current
        self._say('Flipped the tilt', 2000)

    # ------------------------------------------------------------------
    # tracking
    # ------------------------------------------------------------------

    def _setUIBusy(self, busy: bool) -> None:
        super()._setUIBusy(busy)
        self.actionTrack.setEnabled(not busy)
        self.actionFlipTilt.setEnabled(not busy)

    def _setTrack(self, track: pd.DataFrame | None) -> None:
        '''Keep a track, or forget the last one, and draw its path.'''
        self._track = track
        self._trackSaved = track is None
        self.actionSaveTrack.setEnabled(track is not None)
        if track is None:
            self.path.setData([], [])
        else:
            self.path.setData(track['x_p'].to_numpy(dtype=float),
                              track['y_p'].to_numpy(dtype=float))

    def _confirmTrack(self) -> bool:
        '''True if there is no unsaved track, or the user lets it go.'''
        if self._trackSaved:
            return True
        button = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            'ecolitool',
            'The track of the cell has not been saved.  Discard it?',
            button.Discard | button.Cancel,
            button.Cancel,
        )
        return answer == button.Discard

    def _confirmDiscard(self, reason: str) -> bool:
        return self._confirmTrack() and super()._confirmDiscard(reason)

    @Slot()
    def trackCell(self, files: list[str] | None = None) -> None:
        '''Follow the cell of the region through a sequence of images.

        The cell must have been estimated in the image that is shown, which
        is one of the sequence.  Its shape is held fixed and its pose is
        fitted in the images after that one, and then in those before it.
        The images are divided by the background of the window.  Cancel (Esc)
        stops, and keeps the images that are done.

        Parameters
        ----------
        files : list[str], optional
            The images, which are taken in the order of the numbers in their
            names.  Default: ask for them.
        '''
        self._applyOptics()       # first, if they have just been changed
        if self.data is None or self._busy():
            return
        row = self._particleRow()
        if self.particles.entry(row)['properties'] is None:
            self._say('Estimate the cell before tracking it', 8000)
            return
        if not files:
            files, _ = QFileDialog.getOpenFileNames(
                self,
                'Images of the Sequence',
                self._datafile or '',
                'Images (*.png *.tif *.tiff)')
        if not files:
            return
        files = in_order(files)
        shown = Path(self._datafile or '').resolve()
        places = [Path(name).resolve() for name in files]
        if shown not in places:
            self._say('The image that is shown must be one of the sequence',
                      8000)
            return
        if not self._confirmTrack():
            return
        self._setTrack(None)
        self._trackLength = len(files)
        request = TrackRequest(tuple(files),
                               places.index(shown),
                               dict(self.session.properties),
                               deepcopy(self.background),
                               int(self.imageWidget.radius),
                               self.tracked.emit)
        self.tasks.start(Task.TRACK, run_capsule_track, request)

    @Slot(int)
    def _showProgress(self, done: int) -> None:
        if self.tasks.name == Task.TRACK:
            self._say(f'Tracking: {done} of {self._trackLength} images ... '
                      '(Esc stops, and keeps them)')

    def _onTracked(self, track: pd.DataFrame) -> None:
        self._setTrack(track)
        self._say(f'Followed the cell through {len(track)} of '
                  f'{self._trackLength} images: Save Track keeps the path',
                  15000)
        self._warn(track.attrs.get('warning'))

    @Slot()
    def saveTrack(self, filename: str | None = None) -> None:
        '''Save the track of the cell, one row for each image.

        The format follows the suffix of the file name, as for
        :meth:`~pylorenzmie.lmtool.LMTool.LMTool.saveResults`.

        Parameters
        ----------
        filename : str, optional
            Where to write.  Default: ask for it.
        '''
        if self._track is None:
            return
        if not filename:
            filename, _ = QFileDialog.getSaveFileName(
                self,
                'Save Track',
                self._output_path().replace('results_', 'track_'),
                'HDF5 (*.h5);;JSON (*.json);;CSV (*.csv)')
        if not filename:
            return
        metadata = pd.Series(self._track.attrs['metadata'], dtype=object)
        try:
            saved = save_results(self._track, metadata, filename)
        except Exception as error:
            logger.exception('Could not save the track')
            self._say(f'Could not save the track: {error}', 8000)
            return
        self._trackSaved = True
        self._say(f'Saved the track to {saved}', 8000)
