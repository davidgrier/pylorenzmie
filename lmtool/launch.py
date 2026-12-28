'''Start lmtool, showing a splash screen while the pipeline loads.

Importing the analysis pipeline takes seconds, and the first run after an
installation also compiles the Numba kernels.  Nothing slow may therefore be
imported at the top of this module: the window of the splash screen has to
exist before :mod:`pylorenzmie.lmtool.LMTool` is imported.
'''

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Callable
import logging
from pathlib import Path
import sys
from types import TracebackType
from typing import TYPE_CHECKING

try:
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QColor, QFont, QPainter, QPixmap
    from qtpy.QtWidgets import QApplication, QMessageBox, QSplashScreen
except ImportError as error:
    raise ImportError(
        'lmtool needs a Qt binding: install pylorenzmie with the extra '
        'pyqt6, pyqt5 or pyside6, as in pip install "pylorenzmie[pyqt6]"'
    ) from error

from pylorenzmie import __version__
from pylorenzmie.lmtool.arguments import argument_parser

if TYPE_CHECKING:       # slow to import
    from pylorenzmie.lmtool.LMTool import LMTool

logger = logging.getLogger(__name__)


def report_exception(kind: type[BaseException],
                     value: BaseException,
                     traceback: TracebackType | None) -> None:
    '''Report an exception that nothing caught, and keep the program.

    PyQt5 and PyQt6 abort the process when a slot raises an exception and
    ``sys.excepthook`` is the default one, which would close the window and
    lose the fits that have not been saved.  This hook logs the exception,
    and says what happened in a message box.

    Parameters
    ----------
    kind : type
        Class of the exception.
    value : BaseException
        The exception.
    traceback : types.TracebackType or None
        Where it was raised.
    '''
    if issubclass(kind, KeyboardInterrupt):
        sys.__excepthook__(kind, value, traceback)
        return
    logger.error('Unhandled exception', exc_info=(kind, value, traceback))
    try:
        if QApplication.instance() is None:
            return
        box = QMessageBox(QMessageBox.Icon.Critical,
                          'lmtool',
                          f'{kind.__name__}: {value}',
                          QMessageBox.StandardButton.Ok,
                          QApplication.activeWindow())
        box.setInformativeText('The program continues; the error is in '
                               'the log.  Save your work if in doubt.')
        box.exec()
    except Exception:              # the report itself must not raise
        logger.exception('Could not show the exception')


def _splash(title: str = 'lmtool') -> QSplashScreen:
    '''A hologram of a particle, with the name and version on top.

    Parameters
    ----------
    title : str
        The name of the program. Default: ``'lmtool'``.

    The image is rendered by ``tools/make_splash.py``, at twice the size
    on the screen, so that it is sharp on high-resolution displays.
    '''
    pixmap = QPixmap(str(Path(__file__).parent / 'splash.png'))
    pixmap.setDevicePixelRatio(2.)
    width, height = pixmap.width() // 2, pixmap.height() // 2

    painter = QPainter(pixmap)
    painter.setPen(QColor('white'))
    font = QFont()
    font.setPointSize(44)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(
        0,
        0,
        width - 24,
        height - 62,
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        title,
    )
    font.setPointSize(13)
    font.setBold(False)
    painter.setFont(font)
    painter.drawText(
        0,
        0,
        width - 24,
        height - 40,
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        f'pylorenzmie {__version__}',
    )
    painter.end()

    splash = QSplashScreen(pixmap)
    splash.setFont(QFont(splash.font().family(), 11))
    return splash


def show_message(splash: QSplashScreen, message: str) -> None:
    '''Display *message* and repaint before the next slow step.'''
    splash.showMessage(message,
                       Qt.AlignmentFlag.AlignBottom
                       | Qt.AlignmentFlag.AlignRight,
                       QColor('#d9b8f0'))
    QApplication.processEvents()


class UnusableChoice(Exception):
    '''The program cannot run with the options that it was given.'''


def run(name: str,
        parser: ArgumentParser,
        load: Callable[[Namespace, QSplashScreen],
                       Callable[[], LMTool]]) -> None:
    '''Run a program whose main window is an ``LMTool``.

    Parse the command line, show a splash screen while the analysis
    pipeline is imported, and run the main window.

    Parameters
    ----------
    name : str
        The name of the program, for the splash screen.
    parser : argparse.ArgumentParser
        The command line.  What it does not know is left to Qt.
    load : callable
        Does the slow imports, given the arguments and the splash screen,
        and returns the function that makes the window.  It raises
        :class:`UnusableChoice` if the program cannot run, which is
        reported as an error of the command line.
    '''
    logging.basicConfig(level=logging.WARNING,
                        format='%(name)s: %(levelname)s: %(message)s')
    sys.excepthook = report_exception

    args, unparsed = parser.parse_known_args()
    app = QApplication.instance() or QApplication(sys.argv[:1] + unparsed)

    splash = _splash(name)
    splash.show()
    # macOS does not display the splash screen unless it is also raised
    # and activated.
    splash.raise_()
    splash.activateWindow()

    show_message(splash, 'Loading the analysis pipeline...')
    try:
        window = load(args, splash)
    except UnusableChoice as error:
        splash.close()
        parser.error(str(error))

    show_message(splash, 'Starting...')
    tool = window()
    tool.show()
    splash.finish(tool)
    status = app.exec()
    # The program can end without closing the window, which is what stops a
    # task, and Qt aborts if a thread that is running is destroyed.
    tool.tasks.shutdown()
    sys.exit(status)


def _load(args: Namespace,
          splash: QSplashScreen) -> Callable[[], LMTool]:
    '''Import the pipeline and make the model.'''
    from pylorenzmie.theory import model_class
    from pylorenzmie.lmtool.ALMWidget import ALMWidget
    from pylorenzmie.lmtool.LMTool import LMTool

    show_message(splash, 'Preparing the scattering model...')
    try:
        model = model_class(args.backend, args.distorted)
    except (ValueError, ImportError) as error:
        raise UnusableChoice(str(error)) from error
    return lambda: LMTool(ALMWidget.with_model(model),
                          args.filename,
                          args.background,
                          args.dark,
                          args.saturation,
                          args.solver)


def lmtool() -> None:
    '''Start the program.'''
    run('lmtool', argument_parser(), _load)


if __name__ == '__main__':  # pragma: no cover
    lmtool()
