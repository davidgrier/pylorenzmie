'''Draw the pictures of lmtool and ecolitool in the documentation.

Each program opens a hologram that ships with the package or with the
documentation, fits it, and is drawn without a display.  Run it after a change
to a window, and look at what it made::

    python tools/make_screenshots.py [folder]

The pictures go to ``docs/`` unless a folder is given.  It needs PyQt6 and
Numba, and takes about half a minute.  The confidence of a particle is shown
only if CATCH is installed.
'''

import argparse
import os
import tempfile
import time
from pathlib import Path
from typing import Any
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
SIZE = (1100, 900)


def settle(app: Any, tool: Any) -> None:
    '''Run the event loop until the window has nothing left to do.'''
    quiet = 0
    while quiet < 20:
        app.processEvents()
        time.sleep(0.02)
        quiet = 0 if tool.tasks.busy else quiet + 1


def fitted(app: Any, tool: Any) -> None:
    '''Show the window, and estimate and fit the particle in its region.'''
    tool.resize(*SIZE)
    tool.show()
    settle(app, tool)
    tool.estimate()
    settle(app, tool)
    tool.optimize()
    settle(app, tool)


def draw(app: Any, tool: Any, tab: str, path: Path) -> None:
    '''Save a picture of the window with one of its tabs in front.'''
    names = [tool.tabs.tabText(n).lower() for n in range(tool.tabs.count())]
    tool.tabs.setCurrentIndex(names.index(tab))
    settle(app, tool)
    path.parent.mkdir(parents=True, exist_ok=True)
    tool.grab().save(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Draw the pictures of lmtool and ecolitool.')
    parser.add_argument('folder', nargs='?', type=Path, default=ROOT / 'docs')
    folder = parser.parse_args().folder
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    import qtpy  # noqa: F401  (before pyqtgraph, which would choose)
    from pylorenzmie.ecolitool.EColiTool import EColiTool
    from pylorenzmie.ecolitool.launch import example
    from pylorenzmie.lmtool.ALMWidget import ALMWidget
    from pylorenzmie.lmtool.LMTool import LMTool
    from pyqtgraph import mkQApp

    app = mkQApp()
    tool = LMTool(ALMWidget,
                  str(ROOT / 'utilities' / 'data' / 'image0010.png'))
    fitted(app, tool)
    for tab in ('image', 'particles', 'profile', 'fit'):
        draw(app,
             tool,
             tab,
             folder / 'lmtool' / f'LMTool_{tab.capitalize()}Widget.png')
    tool.particles.markSaved()      # nothing to ask about
    tool.close()

    cell = ROOT / 'docs' / 'tutorials' / 'ecoli_oblique.png'
    tool = EColiTool(filename=str(cell), background=128.)
    tool.session.setFixed('spherical', True)        # it was made with none
    fitted(app, tool)
    for tab in ('image', 'fit'):
        draw(app, tool, tab, folder / 'tutorials' / f'ecolitool_{tab}.png')
    tool.particles.markSaved()
    tool.close()

    with tempfile.TemporaryDirectory() as unpacked:
        with ZipFile(ROOT / 'docs' / 'tutorials' / 'ecoli_movie.zip') as movie:
            movie.extractall(unpacked)
        files = [str(path) for path in sorted(Path(unpacked).rglob('*.png'))]
        tool = EColiTool(**{**example(), 'filename': files[0]})
        tool.resize(*SIZE)
        tool.show()
        settle(app, tool)
        tool.trackAll(files)
        settle(app, tool)
        draw(app,
             tool,
             'image',
             folder / 'tutorials' / 'ecolitool_tracks.png')
        tool.saveTrack(str(Path(unpacked) / 'tracks.csv'))
        tool.particles.markSaved()
        tool.close()


if __name__ == '__main__':  # pragma: no cover
    main()
