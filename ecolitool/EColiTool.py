'''The main window of ecolitool.'''

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from qtpy.QtCore import Signal, Slot
from qtpy.QtGui import QAction
from qtpy.QtWidgets import QFileDialog, QMessageBox
import pyqtgraph as pg

from pylorenzmie.analysis.CapsuleEstimator import SHAPE, number
from pylorenzmie.analysis.CellLocalizer import CellLocalizer
from pylorenzmie.ecolitool.EColiWidget import EColiWidget
from pylorenzmie.ecolitool.tasks import REDCHI_LIMIT, run_capsule_estimate
from pylorenzmie.ecolitool.tracking import (Refinement, TrackRequest,
                                            in_order, run_capsule_track,
                                            run_refine_shape, run_track_all)
from pylorenzmie.lmtool.LMTool import LMTool, LoadedImage, logger
from pylorenzmie.lmtool.ParticleTable import ParticleTable
from pylorenzmie.lmtool.results import save_results
from pylorenzmie.lmtool.tasks import Task

#: The parameters of the position and the orientation of a cell.
POSE = ('x_p', 'y_p', 'z_p', 'theta', 'phi')

#: How the parameters of the shape are shown: name, label, decimals, unit.
_SHAPE_TEXT = (('a_p', 'radius', 3, ' μm'),
               ('l_p', 'length', 2, ' μm'),
               ('n_p', 'index', 4, ''))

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
    runs :class:`~pylorenzmie.analysis.FastCapsuleEstimator`, which takes about
    a second, and reports how well the sign of the tilt of the
    cell is determined: a cell tilted toward the camera and one tilted away
    make nearly the same hologram.  Flip Tilt swaps the pose for the one of
    the other sign, so that a fit can be compared.  Track Cell follows the
    cell through a sequence of images, and Refine Shape fits its shape to
    several of them at once.  Track All Cells finds and follows every cell in
    a sequence, with nothing known about them.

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

    #: Number of cells whose spherical aberrations must agree, and how well
    #: (the largest distance from their median, in wavelengths), before the
    #: window offers to hold it fixed.
    AGREEING_CELLS = 3
    AGREEMENT = 0.4

    # the pose that Flip Tilt gives back, or None; set by an estimate
    _mirror: dict[str, float] | None = None

    actionFlipTilt: QAction
    actionTrack: QAction
    actionTrackAll: QAction
    actionSaveTrack: QAction
    actionRefineShape: QAction

    #: Emitted by the thread of a tracking with the number of images done, or
    #: the percentage for all cells.
    tracked = Signal(int)

    # the path of the cell that was tracked last, or of all cells, or None
    _track: pd.DataFrame | None = None
    _trackSaved = True
    _trackRequest: TrackRequest | None = None   # what gave the track

    def __init__(self,
                 controls: type[EColiWidget] = EColiWidget,
                 *args: Any,
                 **kwargs: Any) -> None:
        super().__init__(controls, *args, **kwargs)
        self._handlers[Task.TRACK] = self._onTracked
        self._handlers[Task.REFINE] = self._onRefined
        self._handlers[Task.TRACK_ALL] = self._onTrackedAll
        self.setWindowTitle('ecolitool')
        # the spherical aberration that each cell gave, with these optics
        self._aberrations: dict[tuple, float] = {}
        self._aberrationOptics: tuple[float, ...] = ()

    def _setupParticles(self) -> None:
        super()._setupParticles()
        # CATCH knows spheres
        self.actionCATCH.setChecked(False)
        self.actionCATCH.setEnabled(False)
        self.actionCATCH.setVisible(False)
        self.actionEstimateAberration.setEnabled(False)
        self.actionEstimateAberration.setVisible(False)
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
        self.actionTrackAll = QAction('Track All Cells ...', self)
        self.actionTrackAll.setShortcut('Ctrl+Alt+T')
        self.actionTrackAll.setToolTip(
            'Find and follow every cell in a sequence of images')
        self.actionTrackAll.setStatusTip(self.actionTrackAll.toolTip())
        self.actionTrackAll.triggered.connect(self.trackAll)
        self.actionSaveTrack = QAction('Save Track ...', self)
        self.actionSaveTrack.setEnabled(False)
        self.actionSaveTrack.triggered.connect(self.saveTrack)
        self.menuParticles.addSeparator()
        self.menuParticles.addAction(self.actionTrack)
        self.menuParticles.addAction(self.actionTrackAll)
        self.menuParticles.addAction(self.actionSaveTrack)
        self.actionRefineShape = QAction('Refine Shape', self)
        self.actionRefineShape.setEnabled(False)
        self.actionRefineShape.setToolTip(
            'Fit the shape of the cell to several images of its track')
        self.actionRefineShape.setStatusTip(self.actionRefineShape.toolTip())
        self.actionRefineShape.triggered.connect(self.refineShape)
        self.menuParticles.addAction(self.actionRefineShape)
        self.tracked.connect(self._showProgress)
        self.path = pg.PlotCurveItem(pen=pg.mkPen('c', width=2),
                                     connect='finite')
        self._numbers: list[pg.TextItem] = []    # of the cells, on the image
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
        '''The fast fit of a cell, with the whole image.'''
        image = np.array(self.data, dtype=float)
        saturated = cast(LoadedImage, self._image).saturated
        if saturated is not None:
            image[saturated] = np.nan
        return partial(run_capsule_estimate, image=image)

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
        self._noteAberration(result)

    def _noteAberration(self, result: pd.Series) -> None:
        '''Remember the aberration that a cell gave, and offer to hold it
        fixed when several cells agree on one.

        It belongs to the microscope.  A cell alone may trade some of it for
        its size and its height, and an estimate that need not find it is
        faster.  A fit that is poor does not count.
        '''
        if ('spherical' not in result or 'spherical' in self.session.fixed
                or not result.attrs.get('redchi', np.inf) < REDCHI_LIMIT):
            return
        optics = tuple(self.session.get(name) for name in self.OPTICS)
        if optics != self._aberrationOptics:
            self._aberrationOptics = optics
            self._aberrations.clear()
        place = (self._datafile,
                 round(self.session.get('x_p') / self.PARTICLE_TOLERANCE),
                 round(self.session.get('y_p') / self.PARTICLE_TOLERANCE))
        self._aberrations[place] = float(result.to_dict()['spherical'])
        values = np.array(list(self._aberrations.values()))
        typical = float(np.median(values))
        agree = np.abs(values - typical) <= self.AGREEMENT
        if (np.sum(agree) < self.AGREEING_CELLS
                or np.sum(agree) <= 0.6 * len(values)):
            return
        button = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            'ecolitool',
            f'{np.sum(agree)} of {len(values)} cells agree on a spherical '
            f'aberration of about {typical:.2f} wavelengths.\n\nHold it '
            'fixed at that value for the other cells?',
            button.Yes | button.No,
            button.Yes)
        self._aberrations.clear()       # ask again only for new cells
        if answer == button.Yes:
            self.session.set('spherical', typical)
            self.session.setFixed('spherical', True)
            self._say(f'The spherical aberration is fixed at {typical:.2f}: '
                      'clear its box to fit it again',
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
        self.actionTrackAll.setEnabled(not busy)
        self.actionFlipTilt.setEnabled(not busy)
        self.actionRefineShape.setEnabled(not busy and self._canRefine())

    def _canRefine(self) -> bool:
        '''Whether there is a track of one cell in two images or more.'''
        return (self._track is not None and len(self._track) > 1
                and 'particle' not in self._track)

    def _setTrack(self, track: pd.DataFrame | None) -> None:
        '''Keep a track, or forget the last one, and draw its path.'''
        self._track = track
        self._trackSaved = track is None
        self.actionSaveTrack.setEnabled(track is not None)
        self.actionRefineShape.setEnabled(self._canRefine())
        for text in self._numbers:
            text.setParentItem(None)
            scene = text.scene()
            if scene is not None:
                scene.removeItem(text)
        self._numbers = []
        if track is None:
            self.path.setData([], [])
        elif 'particle' in track:
            self._drawPaths(track)
        else:
            self.path.setData(track['x_p'].to_numpy(dtype=float),
                              track['y_p'].to_numpy(dtype=float))

    def _drawPaths(self, tracks: pd.DataFrame) -> None:
        '''Draw the path of every cell, with its number where it ends.'''
        points = []
        for cell, track in tracks.groupby('particle'):
            path = track[['x_p', 'y_p']].to_numpy(dtype=float)
            points += [path, [[np.nan, np.nan]]]        # a gap
            text = pg.TextItem(str(cell), color='c', anchor=(-0.6, 1.1))
            cast(Any, text).setParentItem(self.imageWidget.image)
            text.setPos(*path[-1])
            self._numbers.append(text)
        x, y = np.vstack(points).T if points else ([], [])
        self.path.setData(x, y)

    def _confirmTrack(self) -> bool:
        '''True if there is no unsaved track, or the user lets it go.'''
        if self._trackSaved:
            return True
        button = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            'ecolitool',
            'The last tracking has not been saved.  Discard it?',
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
        self._startTracking(Task.TRACK, run_capsule_track, files)

    @Slot()
    def trackAll(self, files: list[str] | None = None) -> None:
        '''Find every cell in a sequence of images and follow it.

        Nothing has to be estimated first.  The image that is shown is one of
        the sequence, and is only needed to show the result.  The spherical
        aberration is measured, unless it is fixed.  The images are divided
        by the background of the window.  Cancel (Esc) stops, and keeps
        nothing.

        Parameters
        ----------
        files : list[str], optional
            The images, which are taken in the order of the numbers in their
            names.  Default: ask for them.
        '''
        self._applyOptics()       # first, if they have just been changed
        if self.data is None or self._busy():
            return
        self._startTracking(Task.TRACK_ALL, run_track_all, files)

    def _startTracking(self,
                       task: Task,
                       function: Callable[..., pd.DataFrame],
                       files: list[str] | None) -> None:
        '''Ask for the images, if there are none, and start a tracking.'''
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
        request = TrackRequest(tuple(files),
                               places.index(shown),
                               dict(self.session.properties),
                               deepcopy(self.background),
                               int(self.imageWidget.radius),
                               self.tracked.emit,
                               tuple(self.session.fixed))
        self._trackRequest = request
        self.tasks.start(task, function, request)

    @Slot(int)
    def _showProgress(self, done: int) -> None:
        request = self._trackRequest
        if request is None:
            return
        if self.tasks.name == Task.TRACK_ALL:
            self._say(f'Tracking all cells: {done}% ... (Esc cancels)')
            return
        progress = f'Tracking: {done} of {len(request.files)} images ... '
        if self.tasks.name == Task.TRACK:
            self._say(progress + '(Esc stops, and keeps them)')
        elif self.tasks.name == Task.REFINE:
            self._say(progress + '(Esc cancels)')

    def _onTracked(self, track: pd.DataFrame) -> None:
        self._setTrack(track)
        total = len(cast(TrackRequest, self._trackRequest).files)
        self._say(f'Followed the cell through {len(track)} of '
                  f'{total} images: Save Track keeps the path',
                  15000)
        self._warn(track.attrs.get('warning'))

    def _onTrackedAll(self, tracks: pd.DataFrame) -> None:
        '''Show the paths, and list the cells of the image that is shown.'''
        request = cast(TrackRequest, self._trackRequest)
        if len(tracks) == 0:
            self._say('No cell was found in the images', 15000)
            return
        self._setTrack(tracks)
        spherical = tracks.attrs['metadata']['spherical']
        self.session.set('spherical', spherical)
        names = [*POSE, *SHAPE]
        here = tracks['frame'].to_numpy() == request.first
        self._listCells([dict(zip(names, values, strict=True)) for values in
                         tracks[names].to_numpy(dtype=float)[here].tolist()])
        self._say(f'Followed {tracks["particle"].nunique()} cells through '
                  f'{len(request.files)} images, with a spherical aberration '
                  f'of {spherical:.2f}: Save Track keeps them',
                  15000)

    def _listCells(self, cells: list[dict[str, float]]) -> None:
        '''Put cells in the table as estimates, and go to the nearest one.

        A cell that Optimize has fitted keeps that fit.
        '''
        if not cells:
            return
        x, y = self.session.get('x_p'), self.session.get('y_p')
        rows = []
        for values in cells:
            x_p, y_p = values['x_p'], values['y_p']
            row = self.particles.rowAt(x_p, y_p, self.PARTICLE_TOLERANCE)
            if row is None:
                row = self.particles.add(x_p, y_p, self.imageWidget.radius)
            if self.particles.entry(row)['result'] is None:
                self.particles.setEstimate(
                    row, {**self.session.properties, **values})
            rows.append((np.hypot(x_p - x, y_p - y), row))
        _, row = min(rows)
        self._mirror = None         # it is of an estimate
        self.particles.setCurrent(row)
        properties = self.particles.entry(row)['properties']
        self.imageWidget.setRegion(properties['x_p'],
                                   properties['y_p'],
                                   self.imageWidget.radius)
        self.session.update(properties)

    @Slot()
    def refineShape(self) -> None:
        '''Fit one shape to several images of the track, in the background.

        The images are those in which the orientations of the cell differ
        most.  The cell is then tracked again with the new shape, and the
        user is asked whether to use it.  A parameter of the shape that is
        fixed keeps its value.
        '''
        self._applyOptics()       # first, if they have just been changed
        if self._busy():
            return
        if not self._canRefine() or self._trackRequest is None:
            self._say('Track the cell before refining its shape', 8000)
            return
        fixed = tuple(self.session.fixed)
        if all(name in fixed for name in SHAPE):
            self._say('The radius, length and index are all fixed', 8000)
            return
        request = replace(self._trackRequest, fixed=fixed)
        self.tasks.start(Task.REFINE,
                         run_refine_shape,
                         (request, cast(pd.DataFrame, self._track)))

    def _onRefined(self, refined: Refinement) -> None:
        '''Show the old shape and the new one, and use the one chosen.'''
        old = cast(TrackRequest, self._trackRequest).properties
        new = refined.request.properties
        lines = [f'{label}: {old[name]:.{places}f} → {new[name]:.{places}f}'
                 f'{unit}' for name, label, places, unit in _SHAPE_TEXT]
        lost = len(cast(pd.DataFrame, self._track)) - len(refined.track)
        button = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            'ecolitool',
            f'One shape fitted to {len(refined.images)} images:\n\n'
            + '\n'.join(lines)
            + f'\n\nMean reduced χ² of the track: {refined.before:.2f} → '
            f'{refined.after:.2f}'
            + (f'\nThe new track is {lost} image(s) shorter.'
               if lost > 0 else '')
            + '\n\nUse the new shape and the new track?',
            button.Yes | button.No,
            button.Yes if refined.after <= refined.before else button.No,
        )
        if answer != button.Yes:
            self._say('Kept the shape and the track as they were', 5000)
            return
        self._trackRequest = refined.request
        self._setTrack(refined.track)
        self._usePose({name: number(new[name]) for name in (*POSE, *SHAPE)})
        self._say('Using the new shape and the new track', 8000)
        self._warn(refined.track.attrs.get('warning'))

    def _usePose(self, values: dict[str, float]) -> None:
        '''Give the cell that was tracked its new shape and pose.'''
        x_p, y_p = values['x_p'], values['y_p']
        row = self.particles.rowAt(x_p, y_p, self.PARTICLE_TOLERANCE)
        if row is None:
            row = self.particles.add(x_p, y_p, self.imageWidget.radius)
        self.particles.setCurrent(row)
        self.session.update(values)
        self.particles.setEstimate(row, self.session.properties)
        self._mirror = None         # it is of the old shape

    @Slot()
    def saveTrack(self, filename: str | None = None) -> None:
        '''Save the track of the cell, one row for each image, or those of
        all cells, one row for each cell in each image.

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
        track = self._track
        if 'particle' in track:         # the rows are of images, as for one
            track = track.set_index('frame')
        try:
            saved = save_results(track, metadata, filename)
        except Exception as error:
            logger.exception('Could not save the track')
            self._say(f'Could not save the track: {error}', 8000)
            return
        self._trackSaved = True
        self._say(f'Saved the track to {saved}', 8000)
