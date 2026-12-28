'''Start ecolitool, showing a splash screen while the pipeline loads.

Nothing slow may be imported at the top of this module: the window of the
splash screen has to exist before :mod:`pylorenzmie.ecolitool.EColiTool` is
imported.  :func:`pylorenzmie.lmtool.launch.run` does the rest.
'''

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

# first: it explains what to install when there is no Qt binding
from pylorenzmie.lmtool.launch import UnusableChoice, run
from qtpy.QtWidgets import QSplashScreen

from pylorenzmie.ecolitool.arguments import argument_parser

if TYPE_CHECKING:       # slow to import
    from pylorenzmie.ecolitool.EColiTool import EColiTool


EXAMPLE = Path(__file__).parent.parent / 'utilities' / 'data' / 'ecoli.png'


def example() -> dict[str, Any]:
    '''The hologram of cells that is shown when no file is named.

    Returns
    -------
    dict
        The arguments of ``EColiTool`` for it: the name of the file, and the
        background and the optics in the JSON file beside it.
    '''
    return {'filename': str(EXAMPLE),
            **json.loads(EXAMPLE.with_suffix('.json').read_text())}


def _load(args: Namespace,
          splash: QSplashScreen) -> Callable[[], EColiTool]:
    '''Import the pipeline.'''
    try:
        from pylorenzmie.ecolitool.EColiTool import EColiTool
    except ImportError as error:
        raise UnusableChoice(f'ecolitool needs Numba: {error}') from error
    options = vars(args)
    if args.filename is None and args.background is None:
        options = {**options, **example()}
    return lambda: EColiTool(**options)


def ecolitool() -> None:
    '''Start the program.'''
    run('ecolitool', argument_parser(), _load)


if __name__ == '__main__':  # pragma: no cover
    ecolitool()
