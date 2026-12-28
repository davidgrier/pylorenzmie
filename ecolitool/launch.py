'''Start ecolitool, showing a splash screen while the pipeline loads.

Nothing slow may be imported at the top of this module: the window of the
splash screen has to exist before :mod:`pylorenzmie.ecolitool.EColiTool` is
imported.  :func:`pylorenzmie.lmtool.launch.run` does the rest.
'''

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from typing import TYPE_CHECKING

# first: it explains what to install when there is no Qt binding
from pylorenzmie.lmtool.launch import UnusableChoice, run
from qtpy.QtWidgets import QSplashScreen

from pylorenzmie.ecolitool.arguments import argument_parser

if TYPE_CHECKING:       # slow to import
    from pylorenzmie.ecolitool.EColiTool import EColiTool


def _load(args: Namespace,
          splash: QSplashScreen) -> Callable[[], EColiTool]:
    '''Import the pipeline.'''
    try:
        from pylorenzmie.ecolitool.EColiTool import EColiTool
    except ImportError as error:
        raise UnusableChoice(f'ecolitool needs Numba: {error}') from error
    return lambda: EColiTool(filename=args.filename,
                             background=args.background,
                             dark=args.dark,
                             saturation=args.saturation)


def ecolitool() -> None:
    '''Start the program.'''
    run('ecolitool', argument_parser(), _load)


if __name__ == '__main__':  # pragma: no cover
    ecolitool()
