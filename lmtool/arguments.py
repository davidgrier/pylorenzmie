'''Command line of lmtool.

Imports nothing heavy, so that the application can read its arguments, and
show a splash screen, before the slow imports of the analysis pipeline.
'''

import argparse
from pathlib import Path

from pylorenzmie.backends import BACKENDS

_ROOT = Path(__file__).parent.parent


def add_image_arguments(parser: argparse.ArgumentParser,
                        default: str | None = None) -> None:
    '''Add the image to open, and how to normalize it, to a command line.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The command line, which gets the name of the file and the options
        ``--background``, ``--dark`` and ``--saturation``.
    default : str, optional
        The file to open if none is named.  Default: None, which lets the
        program ask.
    '''
    parser.add_argument(
        'filename',
        type=str,
        default=default,
        nargs='?',
        help=('hologram to open (default: '
              f'{"ask" if default is None else "an example"})'),
    )
    parser.add_argument('-b',
                        '--background',
                        default=None,
                        help='background: image path or intensity value')
    parser.add_argument(
        '-D',
        '--dark',
        type=float,
        default=0.,
        help=('dark count (black level) of the camera, in '
              'gray levels, subtracted before normalizing'),
    )
    parser.add_argument(
        '--saturation',
        type=float,
        default=None,
        help=('gray level at which the camera saturates, such as 4095 '
              'for 12 bits (default: the largest that the file can hold)'),
    )


def argument_parser() -> argparse.ArgumentParser:
    '''The command line of lmtool.

    Returns
    -------
    argparse.ArgumentParser
        Parser of the file to open and of the options ``--background``,
        ``--dark``, ``--saturation``, ``--distorted``, ``--backend`` and
        ``--solver``.
    '''
    default_file = str(_ROOT / 'utilities' / 'data' / 'crop.png')

    parser = argparse.ArgumentParser()
    add_image_arguments(parser, default_file)
    parser.add_argument(
        '-d',
        '--distorted',
        action='store_true',
        help=('model the aberrations as geometric '
              'distortions rather than phase factors '
              '(numpy and numba backends)'),
    )
    parser.add_argument(
        '-B',
        '--backend',
        choices=BACKENDS,
        default=None,
        help=('calculator of the scattering model '
              '(default: PYLORENZMIE_BACKEND, else numba '
              'if installed, else numpy)'),
    )
    parser.add_argument(
        '-s',
        '--solver',
        choices=('auto', 'scipy', 'device'),
        default='auto',
        help=('solver of the fits with a GPU backend (torch, cupy): '
              'auto fits on the GPU when the fit has many pixels and '
              'otherwise with scipy, scipy always uses scipy, and device '
              'always fits on the GPU (default: auto)'),
    )
    return parser
