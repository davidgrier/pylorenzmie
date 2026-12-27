'''pytest configuration.

The Qt application is made here, before any test module is imported.  With
PyQt5 on Linux, a run crashed when the first test that needs it made it, after
the modules of all of the tests had been imported.

A test that destroys a sender of signals leaves queued calls behind, if the
signal was connected to a method that is not a ``@Slot`` (``pyqtgraph`` has
such connections) and no event loop runs.  In QVideo, hundreds of them,
delivered long after the Python objects behind them were gone, crashed the
suite.  Each test here therefore has its calls delivered when it ends.
'''

import contextlib
import os
import sys

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

_app = None
# no Qt binding, or one whose system libraries are missing: the tests that
# need Qt are skipped
with contextlib.suppress(Exception):
    from qtpy.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication(sys.argv[:1])


@pytest.fixture(autouse=True)
def _deliver_queued_calls():
    '''Deliver the calls that a test leaves.'''
    yield
    if _app is not None:
        _app.processEvents()
