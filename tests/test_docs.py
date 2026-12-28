'''The Python examples of the README and of the guides run as they are printed.

The examples of a page run in order, in one namespace, as a reader would type
them, and in a process of their own, because some change settings of the whole
program.  The images that they read are made for them.  An example that needs
an optional library, or a GPU, that is not here is skipped.
'''

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).parent / 'data'

RST = re.compile(r'^( *)\.\. code-block:: python\n\n((?:\1 +.*\n|\n)+)',
                 re.MULTILINE)
MARKDOWN = re.compile(r'^```python\n(.*?)^```', re.MULTILINE | re.DOTALL)

RUNNER = r'''
import json
import sys

OPTIONAL = ('cupy', 'torch', 'numba', 'triton', 'CATCH', 'requires a CUDA')
names = {'__name__': '__main__'}
for number, source in enumerate(json.load(sys.stdin), start=1):
    try:
        exec(compile(source, f'<example {number}>', 'exec'), names)
    except (ImportError, RuntimeError) as error:
        if not any(name in str(error) for name in OPTIONAL):
            raise
        print(f'skipped {number}: {error}', file=sys.stderr)
'''


def examples(path: Path) -> list[str]:
    '''The Python examples of a page.'''
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.md':
        return MARKDOWN.findall(text)
    return [textwrap.dedent(block) for _, block in RST.findall(text)]


def pages() -> list[Path]:
    found = [ROOT / 'README.md',
             ROOT / 'reconstruction' / 'README.md',
             *sorted((ROOT / 'docs').glob('*.rst'))]
    return [page for page in found if page.exists() and examples(page)]


class TestExamples(unittest.TestCase):

    def run_page(self, page: Path) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.make_files(Path(folder))
            result = subprocess.run([sys.executable, '-c', RUNNER],
                                    input=json.dumps(examples(page)),
                                    capture_output=True,
                                    text=True,
                                    cwd=folder,
                                    env=dict(os.environ, MPLBACKEND='Agg'),
                                    timeout=300,
                                    check=False)
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])

    def make_files(self, folder: Path) -> None:
        '''The files that the examples read.'''
        import numpy as np
        from PIL import Image
        for name in ('crop.png', 'image.png', 'hologram.png'):
            shutil.copy(DATA / 'crop.png', folder / name)
        with Image.open(DATA / 'crop.png') as image:
            level = np.full_like(np.asarray(image), 100)
        Image.fromarray(level).save(folder / 'background.png')
        (folder / 'movie').mkdir()
        with Image.open(ROOT / 'utilities' / 'data' / 'ecoli.png') as image:
            part = image.crop((760, 90, 990, 310))      # one cell
            for n in range(2):
                part.save(folder / 'movie' / f'image{n:04d}.png')
        shutil.copy(ROOT / 'analysis' / 'mlp_estimator.npz',
                    folder / 'my_network.npz')

    def test_the_examples_run(self):
        for page in pages():
            with self.subTest(page.name):
                self.run_page(page)

    def test_the_examples_are_found(self):
        names = {page.name for page in pages()}
        self.assertLessEqual({'README.md', 'index.rst', 'quickstart.rst',
                              'conventions.rst', 'training.rst'}, names)
        for page in pages():
            marker = ('```python' if page.suffix == '.md'
                      else '.. code-block:: python')
            count = page.read_text(encoding='utf-8').count(marker)
            self.assertEqual(len(examples(page)), count, page.name)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
