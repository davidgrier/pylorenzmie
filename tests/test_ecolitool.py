'''Tests of ecolitool, the window for holograms of rod-like cells.

They need a Qt binding and Numba, and run without a display.
'''
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    import qtpy     # chooses the Qt binding (QT_API) before pyqtgraph can
    from PIL import Image
    from pyqtgraph import mkQApp
    from qtpy.QtWidgets import QMessageBox
    from pylorenzmie.ecolitool.arguments import argument_parser
    from pylorenzmie.ecolitool.EColiTool import EColiTable, EColiTool
    from pylorenzmie.ecolitool.EColiWidget import EColiWidget
    from pylorenzmie.analysis.CapsuleTracker import (CapsuleTracker,
                                                     POSE,
                                                     SHAPE)
    from pylorenzmie.analysis.Hologram import Hologram
    from pylorenzmie.ecolitool.tasks import (_polish,
                                             problems,
                                             run_capsule_estimate)
    from pylorenzmie.ecolitool.tracking import (TrackRequest, choose,
                                                in_order, run_capsule_track,
                                                run_refine_shape)
    from pylorenzmie.lmtool.background import Background
    from tests.test_cellanalyzer import SPHERICAL, movie
    from pylorenzmie.lmtool.tasks import Cancelled
    from pylorenzmie.theory import Instrument
    from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie
    from tests.test_lmtool import ToolTestCase
    _ready = True
except Exception:   # no Qt binding, no usable platform plugin, or no Numba
    _ready = False
    ToolTestCase = unittest.TestCase

SIZE = 61
OPTICS = {'wavelength': 0.532, 'magnification': 0.1, 'n_m': 1.33}
NOISE = 0.02
TRUTH = {'x_p': 30.4, 'y_p': 29.3, 'z_p': 170., 'a_p': 0.5, 'l_p': 1.8,
         'n_p': 1.40, 'theta': 0.6, 'phi': 0.9}


def setUpModule():
    if _ready:
        mkQApp()


def hologram():
    '''A noisy hologram of the cell TRUTH.'''
    instrument = Instrument(**OPTICS)
    coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))
    model = TMatrixLorenzMie(coordinates=coordinates, instrument=instrument)
    model.particle.properties = TRUTH
    noise = np.random.default_rng(3).normal(size=coordinates.shape[1])
    return (model.hologram() + NOISE * noise).reshape(SIZE, SIZE)


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class EColiToolTestCase(ToolTestCase):

    def tool(self, panel=None, background=None):
        # without a file the window asks for one: decline
        ask = 'pylorenzmie.lmtool.LMTool.QFileDialog.getOpenFileName'
        with mock.patch(ask, return_value=('', '')):
            tool = EColiTool()
        self.addCleanup(tool.close)
        return tool

    def loaded(self):
        tool = self.tool()
        # divided by a background of 100 gray levels, it is the hologram
        tool.background.use(100.)
        tool.data = 100. * hologram()
        tool.session.update({**OPTICS, 'noise': NOISE})
        self.wait(tool)
        return tool


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestWindow(EColiToolTestCase):

    def test_the_panel_has_the_shape_and_the_orientation(self):
        tool = self.tool()
        for name in ('a_p', 'l_p', 'n_p', 'theta', 'phi', 'x_p', 'y_p',
                     'z_p'):
            self.assertIsNotNone(tool.controls.control(name), name)
        self.assertIsInstance(tool.controls, EColiWidget)
        self.assertIsInstance(tool.session.model, TMatrixLorenzMie)

    def test_a_cell_can_be_below_the_focal_plane(self):
        tool = self.tool()
        control = tool.controls.control('z_p')
        control.setValue(-150.)
        self.assertEqual(control.value(), -150.)
        self.assertEqual(tool.session.get('z_p'), -150.)

    def test_the_cell_parameters_are_in_the_session(self):
        tool = self.tool()
        for name in ('a_p', 'l_p', 'n_p', 'k_p', 'theta', 'phi'):
            self.assertIn(name, tool.session.properties)

    def test_the_table_is_the_table_of_cells(self):
        tool = self.tool()
        self.assertIsInstance(tool.particles, EColiTable)
        self.assertIn('theta', tool.particles.COLUMNS)

    def test_catch_is_off(self):
        tool = self.tool()
        self.assertFalse(tool.useCATCH)
        self.assertFalse(tool.actionCATCH.isEnabled())

    def test_there_is_no_profile_tab(self):
        tool = self.tool()
        names = [tool.tabs.tabText(i) for i in range(tool.tabs.count())]
        self.assertNotIn('profile', names)
        self.assertEqual(names, ['image', 'fit', 'particles'])

    def test_moving_the_cell_still_works_without_the_profile(self):
        tool = self.loaded()
        tool.session.update({'x_p': 31., 'y_p': 30.})
        self.assertAlmostEqual(tool.imageWidget.x_p, 31.)

    def test_the_outline_follows_the_cell(self):
        tool = self.loaded()
        tool.session.update({'x_p': 30., 'y_p': 30., 'theta': 0.,
                             'phi': 0., 'a_p': 0.5, 'l_p': 2.})
        x, y = tool.outline.getData()
        pixel = tool.session.get('magnification')
        self.assertAlmostEqual(x.max() - x.min(), (2. + 1.) / pixel)
        self.assertAlmostEqual(y.max() - y.min(), 1. / pixel)
        self.assertAlmostEqual(0.5 * (x.max() + x.min()), 30.)
        tool.session.update({'theta': np.pi / 2})       # end-on
        x, y = tool.outline.getData()
        self.assertAlmostEqual(x.max() - x.min(), 1. / pixel)

    def test_a_cell_that_is_too_big_is_refused_not_raised(self):
        tool = self.loaded()
        refused = []
        tool.preview.refused.connect(refused.append)
        tool.session.update({'a_p': 0.9, 'l_p': 3.0})
        mkQApp().processEvents()
        self.assertEqual(len(refused), 1)
        self.assertIn('larger', refused[0])


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestNoise(EColiToolTestCase):

    def start(self, tool):
        with mock.patch.object(tool.tasks, 'start') as start:
            tool.estimate()
        start.assert_called_once()

    def test_the_estimate_takes_the_noise_of_its_region(self):
        tool = self.loaded()
        image = np.array(tool.data)
        tool._setNoise(image)
        whole = tool.session.get('noise')
        region, *place = tool.crop()
        noisier = (1. + 2. * (region - 1.), *place)
        with mock.patch.object(tool, 'crop', return_value=noisier):
            self.start(tool)
        self.assertGreater(tool.session.get('noise'), 1.5 * whole)

    def test_a_noise_that_the_user_has_set_stays(self):
        tool = self.loaded()
        tool.session.set('noise', 0.031)
        self.start(tool)
        self.assertEqual(tool.session.get('noise'), 0.031)


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestFlipTilt(EColiToolTestCase):

    @staticmethod
    def estimate(mirror=None):
        def run(snapshot, cancel):
            result = pd.Series({'z_p': 180., 'a_p': 0.45, 'l_p': 1.5,
                                'n_p': 1.39, 'theta': 0.5, 'phi': 0.4})
            result.attrs['redchi'] = 1.01
            result.attrs['dchi2'] = 3.
            result.attrs['warning'] = 'not determined'
            if mirror is not None:
                result.attrs['mirror'] = mirror
            return result
        return run

    def test_the_estimate_fills_the_cell_and_reports_the_evidence(self):
        tool = self.loaded()
        other = {'x_p': 31., 'y_p': 30., 'z_p': 181., 'theta': -0.5,
                 'phi': 0.4}
        tool.estimateTask = lambda: self.estimate(other)
        tool.estimate()
        self.wait(tool)
        self.assertEqual(tool.session.get('l_p'), 1.5)
        self.assertEqual(tool.session.get('theta'), 0.5)
        self.assertIn('Δχ²', tool.statusBar().currentMessage())

    def test_flip_uses_the_mirror_of_the_estimate_and_swaps_back(self):
        tool = self.loaded()
        other = {'x_p': 31., 'y_p': 30., 'z_p': 181., 'theta': -0.5,
                 'phi': 0.4}
        tool.session.update({'x_p': 30., 'y_p': 30.})
        tool.estimateTask = lambda: self.estimate(other)
        tool.estimate()
        self.wait(tool)
        first = {k: tool.session.get(k) for k in other}
        tool.flipTilt()
        self.assertEqual(tool.session.get('theta'), -0.5)
        self.assertEqual(tool.session.get('z_p'), 181.)
        tool.flipTilt()
        for name, value in first.items():
            self.assertEqual(tool.session.get(name), value, name)

    def test_an_estimate_sets_the_aberration_only_if_it_is_free(self):
        for fixed in (True, False):
            tool = self.loaded()
            tool.session.setFixed('spherical', fixed)
            values = {name: tool.session.get(name)
                      for name in tool.particles.ESTIMATED}
            tool._pre_estimate = dict(values)
            tool._onEstimated(pd.Series({**values, 'spherical': 1.5}))
            expected = 0. if fixed else 1.5
            self.assertEqual(tool.session.get('spherical'), expected)
            tool.undoEstimate()
            self.assertEqual(tool.session.get('spherical'), 0.)

    def aberrations(self, values, answer, redchi=1.2):
        '''The window after cells gave these aberrations, and its question.'''
        tool = self.tool()
        ask = 'pylorenzmie.ecolitool.EColiTool.QMessageBox.question'
        with mock.patch(ask, return_value=answer) as question:
            for i, value in enumerate(values):
                tool.session.update({'x_p': 40. * i, 'y_p': 30.})
                result = pd.Series({'spherical': value})
                result.attrs['redchi'] = redchi
                tool._noteAberration(result)
        return tool, question

    def test_the_aberration_is_free_until_cells_agree(self):
        yes = QMessageBox.StandardButton.Yes
        tool, question = self.aberrations([1.8, 2.0], yes)
        question.assert_not_called()
        self.assertFalse(tool.session.isFixed('spherical'))
        tool, question = self.aberrations([1.8, 2.0, 2.1], yes)
        question.assert_called_once()
        self.assertTrue(tool.session.isFixed('spherical'))
        self.assertAlmostEqual(tool.session.get('spherical'), 2.0)

    def test_the_aberration_stays_free_if_cells_disagree(self):
        yes = QMessageBox.StandardButton.Yes
        tool, question = self.aberrations([0., 1., 2., 3.], yes)
        question.assert_not_called()
        tool, question = self.aberrations([2., 2., 2.], yes, redchi=5.)
        question.assert_not_called()
        no = QMessageBox.StandardButton.No
        tool, question = self.aberrations([2., 2., 2., 2.], no)
        question.assert_called_once()
        self.assertFalse(tool.session.isFixed('spherical'))

    def test_the_example_has_no_values_from_earlier_fits(self):
        from pylorenzmie.ecolitool.launch import example
        self.assertEqual(set(example()['parameters']),
                         {'wavelength', 'magnification', 'n_m'})

    def test_flip_leaves_another_cell_where_it_is(self):
        tool = self.loaded()
        other = {'x_p': 31., 'y_p': 30., 'z_p': 181., 'theta': -0.5,
                 'phi': 0.4}
        tool.session.update({'x_p': 30., 'y_p': 30.})
        tool.estimateTask = lambda: self.estimate(other)
        tool.estimate()
        self.wait(tool)
        tool.session.update({'x_p': 60., 'y_p': 65., 'theta': 0.7})
        tool.flipTilt()
        self.assertAlmostEqual(tool.session.get('x_p'), 60.)
        self.assertAlmostEqual(tool.session.get('y_p'), 65.)
        self.assertAlmostEqual(tool.session.get('theta'), -0.7)

    def test_a_new_search_forgets_the_mirror(self):
        tool = self.loaded()
        tool._mirror = {'x_p': 31.}
        tool.restart()
        self.assertIsNone(tool._mirror)

    def test_flip_without_an_estimate_negates_the_tilt(self):
        tool = self.loaded()
        tool.session.update({'theta': 0.7, 'phi': 0.2})
        tool.flipTilt()
        self.assertAlmostEqual(tool.session.get('theta'), -0.7)
        self.assertAlmostEqual(tool.session.get('phi'), 0.2)
        tool.flipTilt()
        self.assertAlmostEqual(tool.session.get('theta'), 0.7)

    def test_a_fixed_parameter_keeps_its_value(self):
        tool = self.loaded()
        tool.session.update({'theta': 0.7})
        tool.session.setFixed('theta', True)
        tool.flipTilt()
        self.assertAlmostEqual(tool.session.get('theta'), 0.7)


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestEstimate(EColiToolTestCase):

    def test_the_estimate_finds_the_cell(self):
        tool = self.loaded()
        tool.session.update({'x_p': 30., 'y_p': 29., 'z_p': 150.})
        tool.estimate()
        self.wait(tool, seconds=240)
        for name, tolerance in (('a_p', 0.05), ('l_p', 0.3), ('n_p', 0.02),
                                ('theta', 0.1), ('phi', 0.1)):
            value = tool.session.get(name)
            self.assertAlmostEqual(value, TRUTH[name], delta=tolerance)

    def test_a_poor_fast_fit_is_polished_with_the_full_model(self):
        # a steep cell near the focal plane, which the fast fit gets too short
        path = (Path(__file__).parent.parent
                / 'docs' / 'tutorials' / 'ecoli_endon.png')
        tool = EColiTool(filename=str(path), background=128)
        self.addCleanup(tool.close)
        self.wait(tool)
        tool.session.update({'x_p': 80., 'y_p': 80., 'spherical': 0.})
        tool.session.setFixed('spherical', True)
        tool.estimate()
        self.wait(tool, seconds=240)
        for name, value, tolerance in (('a_p', 0.5, 0.02),
                                       ('l_p', 2.3, 0.15),
                                       ('n_p', 1.39, 0.004),
                                       ('theta', 1., 0.04)):
            self.assertAlmostEqual(tool.session.get(name),
                                   value,
                                   delta=tolerance)

    def test_the_polish_does_not_stop_at_a_wrong_size(self):
        # places where one fit stalls, 0.5 um too short
        path = (Path(__file__).parent.parent
                / 'docs' / 'tutorials' / 'ecoli_endon.png')
        image = np.asarray(Image.open(path)).astype(float)
        hologram = Hologram(np.where(image < 255, image / 128., np.nan))
        instrument = Instrument(wavelength=0.447,
                                magnification=0.048,
                                n_m=1.340,
                                noise=0.02)
        start = {'x_p': 79.248, 'y_p': 81.323, 'phi': -0.503,
                 'a_p': 0.512, 'n_p': 1.394}
        for pose in ({'z_p': 115.395, 'theta': 0.902, 'l_p': 1.782},
                     {'z_p': 115.065, 'theta': 0.904, 'l_p': 1.766}):
            values = {**start, **pose}
            tracker = CapsuleTracker(instrument=instrument,
                                     shape={name: values[name]
                                            for name in SHAPE},
                                     spherical=0.)
            with self.subTest(**pose):
                fit, redchi = _polish(tracker,
                                      hologram,
                                      values,
                                      [*POSE, *SHAPE],
                                      lambda: None)
                self.assertLess(redchi, 1.2)
                self.assertAlmostEqual(fit['l_p'], 2.3, delta=0.1)

    def test_a_fixed_shape_is_held_by_the_estimate(self):
        tool = self.loaded()
        tool.session.update({'x_p': 30., 'y_p': 29., 'a_p': TRUTH['a_p']})
        tool.session.setFixed('a_p', True)
        tool.estimate()
        self.wait(tool, seconds=240)
        self.assertAlmostEqual(tool.session.get('a_p'), TRUTH['a_p'])
        self.assertAlmostEqual(tool.session.get('l_p'),
                               TRUTH['l_p'],
                               delta=0.3)

    def test_optimize_refines_the_pose_and_the_shape(self):
        tool = self.loaded()
        tool.session.update({'x_p': 30.8, 'y_p': 29.0, 'z_p': 176.,
                             'a_p': 0.52, 'l_p': 1.7, 'n_p': 1.395,
                             'theta': 0.5, 'phi': 0.8})
        # all of the pixels: the random quarter that Optimize draws by
        # default depends on the numerical libraries, and the angle and the
        # shape have a valley that a quarter does not always resolve
        tool.fitWidget.optimizer.fraction = 1.
        tool.optimize()
        self.wait(tool, seconds=240)
        for name, tolerance in (('x_p', 0.2), ('y_p', 0.2), ('z_p', 6.),
                                ('a_p', 0.04), ('l_p', 0.3), ('n_p', 0.01),
                                ('theta', 0.08), ('phi', 0.08)):
            value = tool.session.get(name)
            self.assertAlmostEqual(value, TRUTH[name], delta=tolerance)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'cells.csv')
            tool.saveResults(path)
            saved = pd.read_csv(path)
        self.assertEqual(len(saved), 1)
        for name in ('x_p', 'y_p', 'z_p', 'a_p', 'l_p', 'n_p',
                     'theta', 'phi'):
            self.assertIn(name, saved.columns)
            self.assertAlmostEqual(saved[name][0], TRUTH[name], delta=6.)

    def test_the_estimate_can_be_cancelled(self):
        tool = self.loaded()
        tool.estimate()
        tool.tasks.cancel()
        self.wait(tool, seconds=60)
        self.assertFalse(tool.tasks.busy)


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestTask(unittest.TestCase):

    def test_a_cancelled_task_raises_cancelled(self):
        from pylorenzmie.lmtool.tasks import Cancelled, Snapshot
        from pylorenzmie.ecolitool.EColiWidget import EColiWidget
        from pylorenzmie.lmtool.LMSession import LMSession
        session = LMSession(EColiWidget.cls)
        data = hologram()
        coordinates = TMatrixLorenzMie.meshgrid((SIZE, SIZE))[:2]
        snapshot = Snapshot.take(EColiWidget.cls,
                                 session.properties,
                                 data,
                                 coordinates.reshape(2, SIZE, SIZE))
        cancel = __import__('threading').Event()
        cancel.set()
        with self.assertRaises(Cancelled):
            run_capsule_estimate(snapshot, cancel)


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestTrackAll(EColiToolTestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        images, cls.truth = movie(3)
        cls.files = []
        for n, image in enumerate(images, start=8):      # 8, 9 and 10
            cls.files.append(str(cls.folder / f'm{n}.png'))
            raw = np.clip(np.rint(100. * image), 0, 255).astype(np.uint8)
            Image.fromarray(raw).save(cls.files[-1])

    def opened(self):
        '''A window on the second image, that knows only the optics.'''
        tool = self.tool()
        tool.background.use(100.)
        tool.readHologram(self.files[1])
        tool.session.update({'wavelength': 0.64,
                             'magnification': 0.173,
                             'n_m': 1.3315})
        tool._applyOptics()
        self.wait(tool)
        return tool

    def test_every_cell_is_followed_listed_and_saved(self):
        tool = self.opened()
        tool.particles.clear()
        messages = []
        tool.statusBar().messageChanged.connect(messages.append)
        tool.trackAll(self.files[::-1])
        self.assertFalse(tool.actionTrackAll.isEnabled())
        self.wait(tool)
        self.assertTrue(tool.actionTrackAll.isEnabled())
        self.assertTrue(any('100%' in message for message in messages))
        tracks = tool._track
        self.assertEqual(len(tracks), 6)
        self.assertEqual(sorted(set(tracks['file'])),
                         ['m10.png', 'm8.png', 'm9.png'])
        self.assertAlmostEqual(tool.session.get('spherical'),
                               SPHERICAL,
                               delta=0.2)
        # the cells of the image that is shown are in the table
        self.assertEqual(tool.particles.count, 2)
        for cell in self.truth[self.truth['frame'] == 1].to_dict('records'):
            row = tool.particles.rowAt(cell['x_p'], cell['y_p'], 1.)
            entry = tool.particles.entry(row)
            self.assertEqual(entry['status'], 'estimated')
            self.assertAlmostEqual(entry['properties']['l_p'],
                                   cell['l_p'],
                                   delta=0.12)
        self.assertGreaterEqual(tool.particles.current, 0)
        # the paths are drawn apart, each with a number
        x, _ = tool.path.getData()
        self.assertEqual(np.count_nonzero(np.isnan(x)), 2)
        self.assertEqual(len(tool._numbers), 2)
        self.assertFalse(tool.actionRefineShape.isEnabled())
        name = self.folder / 'tracks.json'
        tool.saveTrack(str(name))
        document = json.loads(name.read_text())
        self.assertEqual(len(document['results']), 6)
        self.assertEqual(document['metadata']['magnification'], 0.173)
        self.assertEqual({row['frame'] for row in document['results']},
                         {0, 1, 2})
        name = self.folder / 'tracks.csv'
        tool.saveTrack(str(name))
        header = name.read_text().splitlines()[0].split(',')
        self.assertEqual(header[:3], ['frame', 'file', 'particle'])
        self.assertEqual(len(header), len(set(header)))
        tool.readHologram(self.files[0])
        self.assertEqual(tool._numbers, [])
        self.assertIsNone(tool._track)

    def test_an_aberration_that_is_fixed_is_held(self):
        tool = self.opened()
        tool.session.set('spherical', 1.4)
        tool.session.setFixed('spherical', True)
        tool.trackAll(self.files)
        self.wait(tool)
        tool._trackSaved = True
        self.assertEqual(tool._track.attrs['metadata']['spherical'], 1.4)
        self.assertEqual(tool.session.get('spherical'), 1.4)

    def test_a_fit_is_not_replaced(self):
        tool = self.opened()
        tool.particles.clear()
        row = tool.particles.add(94., 112., 40)
        values = {**tool.session.properties, 'x_p': 94., 'y_p': 112.}
        tool.particles.setResult(row, values, pd.Series({**values,
                                                         'redchi': 1.}))
        tool._listCells([{'x_p': 95., 'y_p': 112., 'l_p': 1.234}])
        entry = tool.particles.entry(row)
        self.assertNotEqual(entry['properties']['l_p'], 1.234)
        self.assertEqual(tool.particles.count, 1)
        tool.particles.markSaved()

    def test_it_can_be_cancelled(self):
        tool = self.opened()
        tool.trackAll(self.files)
        tool.tasks.cancel()
        self.wait(tool)
        self.assertIsNone(tool._track)
        self.assertIn('Cancelled', tool.statusBar().currentMessage())

    def test_the_image_must_be_one_of_the_sequence(self):
        tool = self.opened()
        tool.trackAll(self.files[2:])
        self.assertFalse(tool.tasks.busy)
        self.assertIn('one of the sequence', tool.statusBar().currentMessage())


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestTrack(EColiToolTestCase):

    PLACES = ((33., 35.), (38., 36.), (44., 38.))

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        coordinates = TMatrixLorenzMie.meshgrid((70, 80))
        model = TMatrixLorenzMie(coordinates=coordinates,
                                 instrument=Instrument(**OPTICS))
        rng = np.random.default_rng(5)
        cls.files = []
        for name, (x_p, y_p) in zip(('f8', 'f9', 'f10'),
                                    cls.PLACES,
                                    strict=True):
            model.particle.properties = {**TRUTH, 'x_p': x_p, 'y_p': y_p}
            noise = NOISE * rng.normal(size=coordinates.shape[1])
            image = 100. * (model.hologram() + noise).reshape(70, 80)
            path = cls.folder / f'{name}.png'
            Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(path)
            cls.files.append(str(path))

    def known(self):
        '''A window on the second image, with its cell estimated.'''
        tool = self.tool()
        tool.background.use(100.)
        tool.readHologram(self.files[1])
        tool.tasks.cancel()
        self.wait(tool)
        tool.particles.clear()
        x_p, y_p = self.PLACES[1]
        tool.session.update({**OPTICS, **TRUTH, 'x_p': x_p, 'y_p': y_p,
                             'noise': NOISE, 'spherical': 0.})
        tool.imageWidget.setRegion(x_p, y_p, 25)
        tool.addParticle()
        tool.particles.setEstimate(tool.particles.current,
                                   tool.session.properties)
        return tool

    def request(self, files, first=0, **kwargs):
        x_p, y_p = self.PLACES[1]
        properties = {**OPTICS, **TRUTH, 'x_p': x_p, 'y_p': y_p,
                      'noise': NOISE, 'spherical': 0., 'polarization': 0.}
        background = Background(0., None)
        background.use(100.)
        return TrackRequest(tuple(files),
                            first,
                            properties,
                            background,
                            25,
                            **kwargs)

    def test_files_are_in_the_order_of_their_numbers(self):
        self.assertEqual(in_order(['a10.png', 'a9.png', 'a1.png', '2.png']),
                         ['2.png', 'a1.png', 'a9.png', 'a10.png'])

    def test_a_blank_image_ends_the_track_and_keeps_it(self):
        blank = str(self.folder / 'blank.png')
        Image.fromarray(np.full((70, 80), 100, dtype=np.uint8)).save(blank)
        files = [*self.files[:2], blank, self.files[2]]
        track = run_capsule_track(self.request(files, 1), threading.Event())
        self.assertEqual(list(track.index), [0, 1])
        self.assertIn('blank', track.attrs['warning'])

    def test_the_cell_is_followed_both_ways_and_saved(self):
        tool = self.known()
        tool.trackCell(self.files[::-1])
        self.assertFalse(tool.actionTrack.isEnabled())
        self.wait(tool)
        self.assertTrue(tool.actionTrack.isEnabled())
        x, y = tool.path.getData()
        self.assertTrue(np.allclose(np.transpose([x, y]),
                                    self.PLACES,
                                    atol=0.2))
        # it is not discarded without a question
        ask = 'pylorenzmie.ecolitool.EColiTool.QMessageBox.question'
        no = QMessageBox.StandardButton.Cancel
        with mock.patch(ask, return_value=no) as question:
            tool.readHologram(self.files[0])
        question.assert_called_once()
        self.assertEqual(tool._datafile, self.files[1])
        for suffix in ('json', 'csv'):
            name = self.folder / f'track.{suffix}'
            tool.saveTrack(str(name))
            if suffix == 'csv':
                rows = pd.read_csv(name).to_dict('records')
            else:
                document = json.loads(name.read_text())
                rows = document['results']
                self.assertEqual(document['metadata']['l_p'], TRUTH['l_p'])
            self.assertEqual([row['frame'] for row in rows], [0, 1, 2])
            self.assertEqual([row['file'] for row in rows],
                             ['f8.png', 'f9.png', 'f10.png'])
        with mock.patch(ask, return_value=no) as question:
            tool.readHologram(self.files[0])
        question.assert_not_called()
        self.assertIsNone(tool._track)
        self.assertFalse(tool.actionSaveTrack.isEnabled())

    def refined(self, answer):
        '''A window that has refined a wrong shape, and answered.'''
        tool = self.known()
        self.assertFalse(tool.actionRefineShape.isEnabled())
        tool.session.set('l_p', 1.6)
        tool.particles.setEstimate(tool.particles.current,
                                   tool.session.properties)
        tool.trackCell(self.files)
        self.wait(tool)
        self.assertTrue(tool.actionRefineShape.isEnabled())
        ask = 'pylorenzmie.ecolitool.EColiTool.QMessageBox.question'
        with mock.patch(ask, return_value=answer) as question:
            tool.refineShape()
            self.wait(tool)
            question.assert_called_once()
        self.addCleanup(setattr, tool, '_trackSaved', True)
        return tool, question.call_args.args[2]

    def test_a_shape_is_refined_if_the_user_agrees(self):
        tool, text = self.refined(QMessageBox.StandardButton.Yes)
        self.assertIn('3 images', text)
        self.assertAlmostEqual(tool.session.get('l_p'),
                               TRUTH['l_p'],
                               delta=0.1)
        entry = tool.particles.entry(tool.particles.current)
        self.assertEqual(entry['properties']['l_p'], tool.session.get('l_p'))
        held = tool._track.attrs['metadata']
        self.assertAlmostEqual(held['l_p'], tool.session.get('l_p'), places=6)

    def test_a_shape_that_is_refused_changes_nothing(self):
        tool, _ = self.refined(QMessageBox.StandardButton.No)
        self.assertAlmostEqual(tool.session.get('l_p'), 1.6)
        self.assertAlmostEqual(tool._track.attrs['metadata']['l_p'], 1.6)

    def test_a_shape_that_is_fixed_is_not_refined(self):
        tool = self.known()
        request = self.request(self.files, first=1, fixed=('a_p', 'n_p'))
        track = run_capsule_track(request, threading.Event())
        cancel = threading.Event()
        refined = run_refine_shape((request, track), cancel)
        for name in ('a_p', 'n_p'):
            self.assertEqual(refined.request.properties[name], TRUTH[name])
        cancel.set()
        with self.assertRaises(Cancelled):
            run_refine_shape((request, track), cancel)
        with self.assertRaises(ValueError):
            run_refine_shape((request, track.iloc[:1]), threading.Event())
        tool.refineShape()              # there is no track
        self.assertFalse(tool.tasks.busy)

    def test_the_images_of_a_shape_differ_in_orientation(self):
        track = pd.DataFrame({'theta': [0., 0.01, 0.02, 0.8, 0.],
                              'phi': [0., 0., 0., 0., 1.5],
                              'redchi': [1., 1.1, 1.2, 1.1, 9.]},
                             index=[3, 4, 5, 6, 7])
        self.assertEqual(choose(track, 2), [3, 6])
        self.assertEqual(choose(track), [3, 4, 5, 6])

    def test_a_cell_without_an_estimate_is_not_tracked(self):
        tool = self.known()
        tool.particles.clear()
        tool.trackCell(self.files)
        self.assertFalse(tool.tasks.busy)
        self.assertIn('Estimate', tool.statusBar().currentMessage())

    def test_the_image_that_is_shown_must_be_in_the_sequence(self):
        tool = self.known()
        tool.trackCell([self.files[0], self.files[2]])
        self.assertFalse(tool.tasks.busy)
        self.assertIn('must be one', tool.statusBar().currentMessage())

    def test_what_is_done_is_kept_when_it_is_stopped(self):
        cancel = threading.Event()
        request = self.request(self.files[1:],
                               progress=lambda done: cancel.set())
        track = run_capsule_track(request, cancel)
        self.assertEqual(list(track.index), [0])
        self.assertNotIn('warning', track.attrs)
        with self.assertRaises(Cancelled):
            run_capsule_track(request, cancel)

    def test_a_file_that_cannot_be_read_ends_the_track(self):
        files = [self.files[1], str(self.folder / 'missing.png')]
        track = run_capsule_track(self.request(files), threading.Event())
        self.assertEqual(len(track), 1)
        self.assertIn('missing.png', track.attrs['warning'])


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestProblems(unittest.TestCase):

    def test_a_good_fit_has_no_problem(self):
        self.assertEqual(problems(1.1, 500.), [])

    def test_a_poor_fit_is_reported(self):
        messages = problems(21.8, 500.)
        self.assertEqual(len(messages), 1)
        self.assertIn('poor', messages[0])

    def test_a_nan_chi2_is_a_poor_fit(self):
        self.assertIn('poor', problems(np.nan, 500.)[0])

    def test_an_undetermined_sign_is_reported(self):
        messages = problems(1.1, 3.)
        self.assertEqual(len(messages), 1)
        self.assertIn('sign', messages[0])

    def test_problems_add_up(self):
        self.assertEqual(len(problems(30., 0.)), 2)


@unittest.skipUnless(_ready, 'a Qt binding or Numba is not available')
class TestLaunch(unittest.TestCase):

    def test_the_launcher_shows_the_window_and_runs_the_event_loop(self):
        from pylorenzmie.ecolitool import launch
        ask = 'pylorenzmie.lmtool.LMTool.QFileDialog.getOpenFileName'
        loop = mock.patch('qtpy.QtWidgets.QApplication.exec', return_value=0)
        with mock.patch(ask, return_value=('', '')), loop as run, \
                mock.patch('sys.argv', ['ecolitool']):
            with self.assertRaises(SystemExit) as stopped:
                launch.ecolitool()
        self.assertEqual(stopped.exception.code, 0)
        run.assert_called_once()

    def test_without_a_file_the_example_has_its_own_settings(self):
        from pylorenzmie.ecolitool import launch
        parser = launch.argument_parser()
        with mock.patch.object(EColiTool, 'findParticles') as search:
            tool = launch._load(parser.parse_args([]), mock.Mock())()
            self.addCleanup(tool.close)
        search.assert_called_once_with()
        self.assertEqual(tool._datafile, str(launch.EXAMPLE))
        settings = launch.example()
        for name, value in settings['parameters'].items():
            self.assertEqual(tool.session.get(name), value, name)
        self.assertAlmostEqual(float(np.median(tool.data)), 1., 2)

    def test_the_regions_of_the_example_fit_the_cells(self):
        from pylorenzmie.ecolitool import launch
        parser = launch.argument_parser()
        tool = launch._load(parser.parse_args([]), mock.Mock())()
        self.addCleanup(tool.close)
        ToolTestCase.wait(tool)
        self.assertGreater(tool.particles.count, 0)
        for row in range(tool.particles.count):
            self.assertLess(tool.particles.entry(row)['radius'], 120)

    def test_a_file_that_is_named_does_not_get_the_settings(self):
        from pylorenzmie.ecolitool import launch
        parser = launch.argument_parser()
        for argv in (['a.png'], ['-b', '100']):
            with self.subTest(argv), \
                    mock.patch('pylorenzmie.ecolitool.EColiTool.EColiTool'
                               ) as window:
                launch._load(parser.parse_args(argv), mock.Mock())()
                self.assertNotIn('parameters', window.call_args.kwargs)

    def test_without_numba_the_launcher_says_what_is_missing(self):
        from pylorenzmie.ecolitool import launch
        missing = {'pylorenzmie.ecolitool.EColiTool': None}
        with mock.patch('sys.argv', ['ecolitool']), \
                mock.patch.dict('sys.modules', missing), \
                mock.patch('sys.stderr') as err:
            with self.assertRaises(SystemExit) as stopped:
                launch.ecolitool()
        self.assertEqual(stopped.exception.code, 2)
        said = ''.join(call.args[0] for call in err.write.call_args_list)
        self.assertIn('ecolitool needs Numba', said)


class TestArguments(unittest.TestCase):

    def test_defaults(self):
        from pylorenzmie.ecolitool.arguments import argument_parser
        args = argument_parser().parse_args([])
        self.assertIsNone(args.filename)
        self.assertIsNone(args.background)
        self.assertEqual(args.dark, 0.)
        self.assertIsNone(args.saturation)

    def test_options(self):
        from pylorenzmie.ecolitool.arguments import argument_parser
        args = argument_parser().parse_args(['cell.png', '-b', 'bg.png',
                                             '-D', '3', '--saturation',
                                             '4095'])
        self.assertEqual(args.filename, 'cell.png')
        self.assertEqual(args.background, 'bg.png')
        self.assertEqual(args.dark, 3.)
        self.assertEqual(args.saturation, 4095.)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
