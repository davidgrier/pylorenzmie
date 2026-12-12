'''Command line of ecolitool.

Imports nothing heavy, so that the application can read its arguments, and
show a splash screen, before the slow imports of the analysis pipeline.
'''

import argparse


def argument_parser() -> argparse.ArgumentParser:
    '''The command line of ecolitool.

    Returns
    -------
    argparse.ArgumentParser
        Parser of the file to open and of the options ``--background``,
        ``--dark`` and ``--saturation``.
    '''
    parser = argparse.ArgumentParser(
        prog='ecolitool',
        description='Fit holograms of rod-like cells, such as E. coli.')
    parser.add_argument('filename',
                        type=str,
                        default=None,
                        nargs='?',
                        help='hologram to open (default: ask)')
    parser.add_argument('-b',
                        '--background',
                        dest='background',
                        default=None,
                        help='background: image path or intensity value')
    parser.add_argument('-D',
                        '--dark',
                        type=float,
                        default=0.,
                        help=('dark count (black level) of the camera, in '
                              'gray levels, subtracted before normalizing'))
    parser.add_argument('--saturation',
                        type=float,
                        default=None,
                        help=('gray level at which the camera saturates, '
                              'such as 4095 for 12 bits (default: the '
                              'largest that the file can hold)'))
    return parser
