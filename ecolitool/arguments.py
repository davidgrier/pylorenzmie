'''Command line of ecolitool.

Imports nothing heavy, so that the application can read its arguments, and
show a splash screen, before the slow imports of the analysis pipeline.
'''

import argparse

from pylorenzmie.lmtool.arguments import add_image_arguments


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
    add_image_arguments(parser)
    return parser
