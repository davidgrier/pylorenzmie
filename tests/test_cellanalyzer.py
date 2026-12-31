import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from pylorenzmie.analysis import CellAnalyzer, FastCapsuleEstimator
from pylorenzmie.analysis.CellAnalyzer import _shape, _signs
from pylorenzmie.theory import Instrument
from pylorenzmie.theory.Spherocylinder import director
from pylorenzmie.utilities import Normalizer

SHAPE = (230, 300)
SPHERICAL = 1.5
CELLS = [{'a_p': 0.45, 'l_p': 1.9, 'n_p': 1.366},
         {'a_p': 0.50, 'l_p': 1.3, 'n_p': 1.362}]
POSES = [{'x_p': 90., 'y_p': 110., 'z_p': -120., 'theta': 0.3, 'phi': 0.4},
         {'x_p': 200., 'y_p': 120., 'z_p': -150., 'theta': -0.4, 'phi': -1.}]
STEPS = [np.array([4., 2.]), np.array([-3., 5.])]


def instrument() -> Instrument:
    return Instrument(wavelength=0.64, magnification=0.173, n_m=1.3315)


def movie(frames=4, cells=(0, 1), missing=()):
    '''Images, and the truth: neighbors whose patterns overlap.'''
    painter = FastCapsuleEstimator(instrument())
    rng = np.random.default_rng(5)
    images, truth = [], []
    for frame in range(frames):
        image = 1. + rng.normal(0., 0.015, SHAPE)
        for n in cells:
            if (frame, n) in missing:
                continue
            pose = dict(POSES[n])
            pose['x_p'] += frame * STEPS[n][0]
            pose['y_p'] += frame * STEPS[n][1]
            pose['phi'] += 0.1 * frame
            cell = {**CELLS[n], **pose, 'spherical': SPHERICAL}
            image += painter.hologram(cell, SHAPE) - 1.
            truth.append({'frame': frame, 'cell': n, **cell})
        images.append(image)
    return images, pd.DataFrame(truth)


class TestCellAnalyzer(unittest.TestCase):

    def compare(self, tracks, truth):
        '''Every cell is found where it is, with one number.'''
        self.assertEqual(len(tracks), len(truth))
        numbers = {}
        for row in truth.to_dict('records'):
            near = tracks[tracks['frame'] == row['frame']]
            away = np.hypot(near['x_p'] - row['x_p'], near['y_p'] - row['y_p'])
            found = near.loc[away.idxmin()]
            self.assertLess(away.min(), 0.5)
            self.assertAlmostEqual(found['z_p'], row['z_p'], delta=3.)
            self.assertAlmostEqual(found['a_p'], row['a_p'], delta=0.03)
            self.assertAlmostEqual(found['l_p'], row['l_p'], delta=0.12)
            cosine = abs(director(found['theta'], found['phi'])
                         @ director(row['theta'], row['phi']))
            self.assertGreater(cosine, np.cos(0.12))
            numbers.setdefault(row['cell'], set()).add(found['particle'])
        self.assertTrue(all(len(group) == 1 for group in numbers.values()))

    def test_cells_are_tracked_with_nothing_known_about_them(self):
        images, truth = movie()
        steps = []
        tracker = CellAnalyzer(instrument(),
                              workers=1,
                              progress=lambda *step: steps.append(step))
        tracks = tracker.analyze(images)
        self.compare(tracks, truth)
        self.assertAlmostEqual(tracks.attrs['spherical'], SPHERICAL, delta=0.2)
        self.assertEqual(steps, [(n, 12) for n in range(1, 13)])
        for _, track in tracks.groupby('particle'):
            for name in ('a_p', 'l_p', 'n_p'):
                self.assertAlmostEqual(np.ptp(track[name]), 0.)

    def test_files_and_processes_give_the_same(self):
        images, truth = movie(3)
        with tempfile.TemporaryDirectory() as folder:
            names = []
            for n, image in enumerate(images):
                names.append(Path(folder) / f'{n}.png')
                raw = np.clip(np.rint(100. * image), 0, 255).astype(np.uint8)
                Image.fromarray(raw).save(names[-1])
            tracks = CellAnalyzer(instrument(),
                                 spherical=SPHERICAL,
                                 workers=2).analyze(names)
        self.compare(tracks, truth)

    def test_a_cell_that_is_missed_keeps_its_number(self):
        images, truth = movie(5, missing=[(2, 0)])
        tracks = CellAnalyzer(instrument(),
                             spherical=SPHERICAL,
                             workers=1).analyze(images)
        self.compare(tracks, truth)

    def test_dust_is_not_a_cell(self):
        y, x = np.indices(SHAPE)
        r = np.hypot(x - 150., y - 100.)
        tracker = CellAnalyzer(instrument(), spherical=SPHERICAL, workers=1)
        for height, width in ((0.3, 3.), (0.3, 6.), (-0.3, 3.), (-0.3, 6.)):
            with self.subTest(height=height, width=width):
                images, _ = movie(1, cells=())
                images[0] += height * np.exp(-(r / width)**2)
                tracks = tracker.analyze(images)
                self.assertEqual(len(tracks), 0)
                self.assertIn('particle', tracks.columns)

    def test_it_can_be_stopped(self):
        class Stop(Exception):
            pass

        def stop(done, total):
            raise Stop

        for workers in (1, 2):
            tracker = CellAnalyzer(instrument(), workers=workers, progress=stop)
            with self.subTest(workers=workers), self.assertRaises(Stop):
                tracker.analyze(movie(3)[0])

    def test_what_cannot_be_done_is_refused(self):
        tracker = CellAnalyzer(instrument(), workers=1)
        with self.assertRaisesRegex(ValueError, 'no images'):
            tracker.analyze([])
        with self.assertRaisesRegex(ValueError, 'no cell'):
            tracker.analyze(movie(1, cells=())[0])
        with self.assertRaisesRegex(OSError, 'nowhere'):
            tracker.analyze(['nowhere.png'])

    def test_saturated_pixels_are_left_out(self):
        raw = np.full((20, 20), 100, dtype=np.uint8)
        raw[3, 4] = 255
        image = CellAnalyzer().read(raw)
        self.assertTrue(np.isnan(image[3, 4]))
        self.assertEqual(np.nanmax(image), 1.)
        # a level that is given counts for any type of image
        tracker = CellAnalyzer(normalizer=Normalizer(saturation=200.))
        image = tracker.read(raw.astype(float))
        self.assertTrue(np.isnan(image[3, 4]))


class TestOldName(unittest.TestCase):

    def test_it_imports_with_a_warning(self):
        with self.assertWarns(DeprecationWarning):
            from pylorenzmie.analysis import CellTracker
        self.assertIs(CellTracker, CellAnalyzer)
        with self.assertRaises(ImportError):
            from pylorenzmie.analysis import CellCounter


class TestPracticeMovie(unittest.TestCase):

    def test_the_guides_say_what_it_gives(self):
        root = Path(__file__).parent.parent
        with tempfile.TemporaryDirectory() as folder:
            with ZipFile(root / 'docs' / 'tutorials' / 'ecoli_movie.zip') as z:
                z.extractall(folder)
            files = sorted((Path(folder) / 'movie').glob('*.png'))
            self.assertEqual(len(files), 6)
            # the example of ecolitool is its first image
            example = root / 'utilities' / 'data' / 'ecoli.png'
            self.assertEqual(files[0].read_bytes(), example.read_bytes())
            tracks = CellAnalyzer(instrument(), workers=2).analyze(files)
        self.assertEqual(tracks.groupby('particle').size().tolist(), [6] * 5)
        self.assertAlmostEqual(tracks.attrs['spherical'], 1.9, delta=0.2)
        length = tracks['l_p'] + 2. * tracks['a_p']
        self.assertTrue(length.between(2., 4.).all())


class TestTrack(unittest.TestCase):

    def test_an_image_without_evidence_follows_its_neighbors(self):
        def row(frame, theta, dchi2):
            pose = {'x_p': 0., 'y_p': 0., 'z_p': 1., 'phi': 0.2}
            return {'frame': frame, **pose, 'theta': theta, 'dchi2': dchi2,
                    'mirror': {**pose, 'theta': -theta}}
        track = [row(0, 0.5, 400.), row(1, -0.5, 1.), row(2, 0.5, 400.)]
        signs = _signs(track)
        self.assertEqual([r['theta'] for r in signs], [0.5] * 3)
        # the evidence is for the sign that the row has
        self.assertEqual([r['dchi2'] for r in signs], [400., -1., 400.])
        # but strong evidence stands
        track[1]['dchi2'] = 1000.
        self.assertEqual(_signs(track)[1]['theta'], -0.5)

    def test_the_shape_counts_what_each_image_knows(self):
        def cell(length, error):
            errors = {'a_p': 0.01, 'l_p': error, 'n_p': 0.001}
            return {'a_p': 0.45, 'l_p': length, 'n_p': 1.36,
                    'covariance': {a: {b: errors[a]**2 * (a == b)
                                       for b in errors} for a in errors}}
        shape = _shape([cell(2., 0.01), cell(2.02, 0.01), cell(1.8, 0.5)])
        self.assertAlmostEqual(shape['l_p'], 2.01, delta=0.01)
        # one that is far from the others does not count
        shape = _shape([cell(2., 0.05)] * 4 + [cell(0.2, 0.01)])
        self.assertAlmostEqual(shape['l_p'], 2.)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
