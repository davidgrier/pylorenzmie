'''Start ecolitool, showing a splash screen while the pipeline loads.

Nothing slow may be imported at the top of this module: the window of the
splash screen has to exist before :mod:`pylorenzmie.ecolitool.EColiTool` is
imported.  The splash screen and the handling of exceptions are those of
:mod:`pylorenzmie.lmtool.launch`.
'''

import logging
import sys

# first: it explains what to install when there is no Qt binding
from pylorenzmie.lmtool.launch import _splash, report_exception, show_message
from qtpy.QtWidgets import QApplication

from pylorenzmie.ecolitool.arguments import argument_parser


def ecolitool() -> None:
    '''Start the program.

    Parse the command line, show a splash screen while the analysis
    pipeline is imported, and run the main window.
    '''
    logging.basicConfig(level=logging.WARNING,
                        format='%(name)s: %(levelname)s: %(message)s')
    sys.excepthook = report_exception

    parser = argument_parser()
    args, unparsed = parser.parse_known_args()
    app = QApplication.instance() or QApplication(sys.argv[:1] + unparsed)

    splash = _splash('ecolitool')
    splash.show()
    # macOS does not display the splash screen unless it is also raised
    # and activated.
    splash.raise_()
    splash.activateWindow()

    show_message(splash, 'Loading the analysis pipeline...')
    try:
        from pylorenzmie.ecolitool.EColiTool import EColiTool
    except ImportError as error:
        splash.close()
        parser.error(f'ecolitool needs Numba: {error}')

    show_message(splash, 'Starting...')
    tool = EColiTool(filename=args.filename,
                     background=args.background,
                     dark=args.dark,
                     saturation=args.saturation)
    tool.show()
    splash.finish(tool)
    status = app.exec()
    # The program can end without closing the window, which is what stops a
    # task, and Qt aborts if a thread that is running is destroyed.
    tool.tasks.shutdown()
    sys.exit(status)


if __name__ == '__main__':  # pragma: no cover
    ecolitool()
