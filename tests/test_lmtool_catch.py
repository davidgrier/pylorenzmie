'''Tests of the optional use of CATCH in lmtool.

The tests of the window need a Qt binding and run without a display; those
of the networks need CATCH, and are skipped without it.
'''
import importlib.machinery
import importlib.util
import os
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    import qtpy     # chooses the Qt binding (QT_API) before pyqtgraph can
    from pyqtgraph import mkQApp
    from pylorenzmie.analysis import catch_available
    from qtpy.QtWidgets import QMessageBox
    from pylorenzmie.lmtool.LMWidget import LMWidget
    from pylorenzmie.lmtool.tasks import (Cancelled, LocalizeRequest,
                                          Snapshot, run_calibrate,
                                          run_estimate, run_localize)
    from pylorenzmie.theory import LorenzMie
    from tests.test_catchanalyzer import StandIn, analyzer, detections
    from tests.test_lmtool import ToolTestCase
    _qt = True
except Exception:       # no Qt binding, or no usable platform plugin
    _qt = False
    ToolTestCase = unittest.TestCase

_spec = importlib.util.find_spec('CATCH')
_catch = _spec is not None and _spec.origin is not None
INSTRUMENT = dict(wavelength=0.447, magnification=0.048, n_m=1.34)


def setUpModule():
    if _qt:
        mkQApp()


@unittest.skipUnless(_qt, 'a Qt binding is not available')
class TestCatchAction(ToolTestCase):

    def test_a_directory_named_catch_is_not_catch(self):
        spec = importlib.machinery.ModuleSpec
        namespace = spec('CATCH', None, is_package=True)
        installed = spec('CATCH', None, origin='__init__.py')
        for found, available in ((None, False),
                                 (namespace, False),
                                 (installed, True)):
            with mock.patch('importlib.util.find_spec', return_value=found):
                self.assertEqual(catch_available(), available)

    def installed(self):
        '''A window that finds CATCH, which finds nothing.'''
        nothing = pd.DataFrame(columns=['x_p', 'y_p', 'bbox'])
        with mock.patch('pylorenzmie.lmtool.LMTool.catch_available',
                        return_value=True):
            with mock.patch('pylorenzmie.lmtool.LMTool.run_localize',
                            return_value=nothing):
                return self.tool()

    def test_it_is_used_when_catch_is_installed(self):
        self.assertEqual(catch_available(), _catch)
        tool = self.installed()
        self.assertTrue(tool.actionCATCH.isEnabled())
        self.assertTrue(tool.useCATCH)
        tool.actionCATCH.setChecked(False)     # the user may do without
        self.assertFalse(tool.useCATCH)

    def test_it_is_disabled_when_catch_is_not_installed(self):
        with mock.patch('pylorenzmie.lmtool.LMTool.catch_available',
                        return_value=False):
            tool = self.tool()
        self.assertFalse(tool.actionCATCH.isEnabled())
        self.assertIn('not installed', tool.actionCATCH.toolTip())
        tool.actionCATCH.setChecked(True)
        self.assertFalse(tool.useCATCH)

    def test_find_particles_tells_the_task_to_use_catch(self):
        tool = self.installed()
        requests = []

        def localize(request, cancel):
            requests.append(request)
            return pd.DataFrame(columns=['x_p', 'y_p', 'bbox'])

        with mock.patch('pylorenzmie.lmtool.LMTool.run_localize', localize):
            tool.findParticles()
            self.wait(tool)
            tool.actionCATCH.setChecked(False)
            tool.findParticles()
            self.wait(tool)
        self.assertEqual([r.catch for r in requests], [True, False])
        self.assertEqual(requests[0].instrument,
                         INSTRUMENT | dict(spherical=0.))

    def test_estimate_tells_the_task_to_use_catch(self):
        tool = self.installed()
        snapshots = []

        def estimate(snapshot, cancel):
            snapshots.append(snapshot)
            return pd.Series(dict(z_p=300., a_p=1., n_p=1.45))

        with mock.patch('pylorenzmie.lmtool.LMTool.run_estimate', estimate):
            tool.estimate()
            self.wait(tool)
            tool.actionCATCH.setChecked(False)
            tool.estimate()
            self.wait(tool)
        self.assertEqual([s.catch for s in snapshots], [True, False])

    def calibrate(self, tool, spherical=1.7, problem='', answer=None):
        '''Measure the aberration, with a stand-in for CATCH.'''
        found = SimpleNamespace(spherical=spherical,
                                uncertainty=0.1,
                                problem=problem,
                                particles=[None] * 12)
        box = 'pylorenzmie.lmtool.LMTool.QMessageBox.question'
        with mock.patch('pylorenzmie.lmtool.LMTool.run_calibrate',
                        return_value=found) as run, \
                mock.patch(box, return_value=answer) as question:
            tool.actionEstimateAberration.trigger()
            self.wait(tool)
        return run, question

    def test_the_aberration_is_measured_and_held_fixed(self):
        tool = self.installed()
        tool.session.setFixed('spherical', False)
        run, question = self.calibrate(tool)
        request = run.call_args.args[0]
        self.assertEqual(request.instrument, INSTRUMENT | dict(spherical=0.))
        self.assertIs(request.image, tool.data)
        question.assert_not_called()
        self.assertEqual(tool.session.get('spherical'), 1.7)
        self.assertTrue(tool.session.isFixed('spherical'))
        self.assertIn('1.70 ± 0.10', tool.statusBar().currentMessage())
        self.assertTrue(tool.actionEstimateAberration.isEnabled())

    def test_a_doubtful_aberration_is_used_only_if_the_user_agrees(self):
        tool = self.installed()
        button = QMessageBox.StandardButton
        for answer, expected in ((button.No, 0.), (button.Yes, 1.7)):
            _, question = self.calibrate(tool,
                                         problem='only 2 particles',
                                         answer=answer)
            self.assertIn('only 2 particles', question.call_args.args[2])
            self.assertEqual(tool.session.get('spherical'), expected)

    def test_an_aberration_that_is_not_found_changes_nothing(self):
        tool = self.installed()
        _, question = self.calibrate(tool,
                                     spherical=np.nan,
                                     problem='no particle was found')
        question.assert_not_called()
        self.assertEqual(tool.session.get('spherical'), 0.)
        self.assertIn('no particle', tool.statusBar().currentMessage())

    def test_the_aberration_needs_catch_and_a_control(self):
        self.assertFalse(self.tool().actionEstimateAberration.isEnabled())
        with mock.patch('pylorenzmie.lmtool.LMTool.catch_available',
                        return_value=True), \
                mock.patch('pylorenzmie.lmtool.LMTool.run_localize',
                           return_value=pd.DataFrame(
                               columns=['x_p', 'y_p', 'bbox'])):
            tool = self.tool(LMWidget)
        self.assertFalse(tool.actionEstimateAberration.isEnabled())

    def test_a_warning_of_catch_is_shown(self):
        tool = self.installed()
        found = pd.DataFrame(columns=['x_p', 'y_p', 'bbox'])
        found.attrs['warning'] = 'CATCH may not suit these pixels'
        with mock.patch('pylorenzmie.lmtool.LMTool.run_localize',
                        return_value=found):
            with self.assertLogs(level='WARNING'):
                tool.findParticles()
                self.wait(tool)
        self.assertEqual(tool.statusBar().currentMessage(),
                         found.attrs['warning'])


@unittest.skipUnless(_qt, 'a Qt binding is not available')
class TestCatchTasksStandIn(unittest.TestCase):

    def run_with(self, found, request):
        app = StandIn(found=found)
        with mock.patch.object(analyzer, '_app', return_value=app):
            return app, run_localize(request, threading.Event())

    def test_the_strongest_candidates_come_first(self):
        found = detections([0.3, 0.9, 0.6])
        saturated = np.zeros((64, 64), bool)
        image = np.ones((64, 64))
        request = LocalizeRequest(image, 2, True, INSTRUMENT, saturated)
        app, result = self.run_with(found, request)
        self.assertEqual(list(result.confidence), [0.9, 0.6])
        self.assertEqual(result.attrs['nfound'], 3)
        self.assertEqual(result.attrs['warning'], '')
        self.assertIs(app.saturation, saturated)
        self.assertEqual(app.instrument, INSTRUMENT)

    def test_the_estimate_corrects_for_the_aberration(self):
        coordinates = LorenzMie.meshgrid((64, 64), flatten=False)
        properties = INSTRUMENT | dict(x_p=32., y_p=32., spherical=1.5)
        snapshot = Snapshot.take(LorenzMie,
                                 properties,
                                 np.ones((64, 64)),
                                 coordinates,
                                 catch=True)
        app = StandIn()
        with mock.patch.object(analyzer, '_app', return_value=app):
            run_estimate(snapshot, threading.Event())
        self.assertEqual(app.instrument, INSTRUMENT | dict(spherical=1.5))

    def test_an_aberration_that_catch_refuses(self):
        app = StandIn()
        app.analyze = mock.Mock(side_effect=ValueError(
            'a spherical aberration of 6 is outside the range'))
        aberrated = INSTRUMENT | dict(spherical=6.)
        request = LocalizeRequest(np.ones((64, 64)), 10, True, aberrated)
        with mock.patch.object(analyzer, '_app', return_value=app), \
                self.assertRaisesRegex(ValueError, 'uncheck Use CATCH'):
            run_localize(request, threading.Event())
        app.analyze.side_effect = ValueError('something else')
        with mock.patch.object(analyzer, '_app', return_value=app), \
                self.assertRaisesRegex(ValueError, '^something else$'):
            run_localize(request, threading.Event())

    def test_the_calibration_ignores_the_aberration_of_the_panel(self):
        aberrated = INSTRUMENT | dict(spherical=6.)
        request = LocalizeRequest(np.ones((64, 64)), 10, True, aberrated)
        app = StandIn()
        cancel = threading.Event()
        with mock.patch.object(analyzer, '_app', return_value=app), \
                mock.patch.object(analyzer.importlib, 'import_module') as get:
            result = run_calibrate(request, cancel)
            calibrator = get.return_value.Calibrator.return_value
            self.assertIs(result, calibrator.return_value)
            self.assertEqual(app.instrument, INSTRUMENT)
            calibrator.side_effect = lambda *_, **__: cancel.set()
            for _ in range(2):          # during the calibration, and before
                with self.assertRaises(Cancelled):
                    run_calibrate(request, cancel)
        self.assertEqual(calibrator.call_count, 2)

    def test_finding_nothing_gives_an_empty_table(self):
        request = LocalizeRequest(np.ones((64, 64)), 10, True, INSTRUMENT)
        _, result = self.run_with(pd.DataFrame(), request)
        self.assertEqual(len(result), 0)
        self.assertIn('bbox', result.columns)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
