'''pytest configuration.

A test that destroys a sender of signals leaves queued calls behind, if the
signal was connected to a method that is not a ``@Slot`` (``pyqtgraph`` has
such connections) and no event loop runs.  In QVideo, hundreds of them,
delivered long after the Python objects behind them were gone, crashed the
suite.  Each test here therefore has its calls delivered when it ends.
'''

import os
import sys

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


@pytest.fixture(autouse=True)
def _deliver_queued_calls():
    '''Deliver the calls that a test leaves, if it uses Qt at all.'''
    yield
    widgets = sys.modules.get('qtpy.QtWidgets')
    if widgets is not None:
        app = widgets.QApplication.instance()
        if app is not None:
            app.processEvents()
