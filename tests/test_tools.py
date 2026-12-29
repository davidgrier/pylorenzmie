'''The scripts in tools/ make files that the package ships.

They are not part of the package, so they are loaded from their files.  The
tests check that each script can be imported without doing its work, that
the pieces work on small inputs, and that what a script made last time
still agrees with what it makes now.
'''
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'tools'


def load(name: str):
    '''Import a script of tools/ by its file name.'''
    spec = importlib.util.spec_from_file_location(
        f'tools_{name}', TOOLS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path: Path) -> np.ndarray:
    '''Read an image as RGB.'''
    return np.asarray(Image.open(path).convert('RGB'))


class TestMakeSplash(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tool = load('make_splash')

    def test_importing_does_not_write_the_image(self):
        before = self.tool.PATH.stat().st_mtime_ns
        load('make_splash')
        self.assertEqual(self.tool.PATH.stat().st_mtime_ns, before)

    def test_the_image_has_the_size_of_the_splash_screen(self):
        image = self.tool.render()
        self.assertEqual(image.shape,
                         (self.tool.HEIGHT, self.tool.WIDTH, 3))
        self.assertEqual(image.dtype, np.uint8)

    def test_the_shipped_image_is_what_the_script_makes(self):
        shipped = read(self.tool.PATH)
        made = self.tool.render()
        self.assertEqual(shipped.shape, made.shape)
        difference = np.abs(shipped.astype(int) - made.astype(int))
        # a pixel may differ by a level between platforms, not by more
        self.assertLessEqual(
            difference.max(),
            2,
            'run python tools/make_splash.py',
        )

    def test_main_saves_the_image(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'splash.png'
            with patch.object(self.tool, 'PATH', path), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.tool.main()
            saved = read(path)
        self.assertEqual(saved.shape, (self.tool.HEIGHT, self.tool.WIDTH, 3))
        self.assertIn('bytes', out.getvalue())


@unittest.skipUnless(importlib.util.find_spec('sklearn'),
                     'scikit-learn is not installed')
class TestTrainMLPEstimator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tool = load('train_mlp_estimator')

    def test_the_profile_length_is_that_of_the_estimator(self):
        from pylorenzmie.analysis.MLPEstimator import MLPEstimator
        self.assertEqual(self.tool.N_FEATURES, MLPEstimator.n_features)

    def test_the_output_is_the_weights_that_the_estimator_loads(self):
        module = importlib.import_module('pylorenzmie.analysis.MLPEstimator')
        self.assertEqual(self.tool.OUTPUT.resolve(),
                         module._default_weights().resolve())

    def test_the_network_goes_to_the_output_file_that_is_named(self):
        args = self.tool.parse_args(['--output', 'elsewhere.npz'])
        self.assertEqual(args.output, Path('elsewhere.npz'))
        self.assertFalse(args.regen)

    def test_the_default_output_is_the_network_that_ships(self):
        args = self.tool.parse_args([])
        self.assertEqual(args.output, self.tool.OUTPUT)

    def test_the_model_is_evaluated_along_a_radius(self):
        model = self.tool._make_model()
        radii = np.arange(self.tool.N_FEATURES)
        np.testing.assert_array_equal(model.coordinates[0], radii)
        np.testing.assert_array_equal(model.coordinates[1], 0.)
        self.assertEqual(model.instrument.wavelength,
                         self.tool.INSTRUMENT['wavelength'])

    def test_generated_data_has_the_shape_of_the_training_set(self):
        model = self.tool._make_model()
        rng = np.random.default_rng(0)
        with patch.object(self.tool, 'N_TRAIN', 20), \
                contextlib.redirect_stdout(io.StringIO()):
            X, y = self.tool.generate_data(model, rng)
        self.assertEqual(X.shape[1], self.tool.N_FEATURES)
        self.assertEqual(y.shape[1], 3)
        self.assertEqual(len(X), len(y))
        self.assertTrue(np.isfinite(X).all())
        low, high = self.tool.BOUNDS['z_p']
        self.assertTrue(((y[:, 0] >= low) & (y[:, 0] <= high)).all())

    def test_the_pipeline_fits_and_predicts_in_the_original_scale(self):
        model = self.tool._make_model()
        rng = np.random.default_rng(1)
        with patch.object(self.tool, 'N_TRAIN', 40), \
                contextlib.redirect_stdout(io.StringIO()):
            X, y = self.tool.generate_data(model, rng)
        with patch.object(self.tool, 'HIDDEN', (8,)):
            pipe = self.tool.build_pipeline()
        pipe.set_params(regressor__regressor__max_iter=20)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            pipe.fit(X, y)
            self.tool.evaluate(pipe, X, y)
        predicted = pipe.predict(X)
        self.assertEqual(predicted.shape, y.shape)
        self.assertTrue((predicted[:, :2] > 0).all())    # z_p and a_p
        self.assertIn('MAE', out.getvalue())

    def test_the_cache_is_used_unless_a_new_set_is_asked_for(self):
        data = dict(X=np.zeros((3, 4)), y=np.ones((3, 3)))
        with patch.object(self.tool, '_CACHE') as cache, \
                patch.object(self.tool.np, 'load', return_value=data), \
                contextlib.redirect_stdout(io.StringIO()):
            cache.exists.return_value = True
            X, y = self.tool.load_or_generate()
        self.assertEqual(X.shape, (3, 4))
        self.assertEqual(y.shape, (3, 3))


class TestBenchmarkFits(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tool = load('benchmark_fits')

    def test_importing_does_not_run_the_benchmark(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            load('benchmark_fits')
        self.assertEqual(out.getvalue(), '')

    def test_the_processor_always_works(self):
        self.assertIsNotNone(self.tool.calculator('cpu'))

    def test_a_backend_that_does_not_work_is_none(self):
        with patch.dict('sys.modules',
                        {'pylorenzmie.theory.cupyLorenzMie': None}):
            self.assertIsNone(self.tool.calculator('cupy'))

    def test_a_simulation_is_an_image_and_a_start(self):
        hologram, start = self.tool.simulate(41)
        self.assertEqual(hologram.shape, (41, 41))
        self.assertAlmostEqual(start['a_p'], 1.01)
        again, _ = self.tool.simulate(41)
        np.testing.assert_array_equal(hologram.data, again.data)

    def test_agreement_is_in_units_of_the_uncertainty(self):
        reference = dict(x_p=10., dx_p=0.1, a_p=1., da_p=0.01)
        result = dict(x_p=10.05, dx_p=0.11, a_p=1., da_p=0.01)
        shift, spread = self.tool.agreement(result,
                                            reference,
                                            ('x_p', 'a_p'))
        self.assertAlmostEqual(shift, 0.5)
        self.assertAlmostEqual(spread, 10.)

    def test_the_table_has_a_line_for_each_fit(self):
        rows = self.tool.benchmark(sizes=(41,),
                                   backends=('cpu',),
                                   repeats=1)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row.backend, row.solver), ('cpu', 'scipy'))
        self.assertEqual(row.pixels, 41 * 41)
        self.assertAlmostEqual(row.speedup['robust'], 1.)
        self.assertEqual(row.shift, 0.)
        text = self.tool.table(rows)
        self.assertEqual(len(text.splitlines()), 3)
        self.assertIn('cpu', text)

    def test_the_script_prints_the_versions_and_the_table(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.tool.main(['--sizes', '41',
                            '--backends', 'cpu',
                            '--repeats', '1'])
        self.assertIn('pylorenzmie', out.getvalue())
        self.assertIn('least squares', out.getvalue())



@unittest.skipUnless(importlib.util.find_spec('numba'), 'needs Numba')
class TestBenchmarkCells(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tool = load('benchmark_cells')

    def test_a_cell_is_the_same_at_every_call(self):
        one, two = (self.tool.make_cell(3) for _ in range(2))
        self.assertTrue(np.array_equal(one.image, two.image))
        self.assertEqual(one.truth, two.truth)

    def test_the_judge(self):
        truth = self.tool.make_cell(3).truth
        judge = self.tool.judge
        self.assertTrue(all(judge(truth, truth, 0.1).values()))
        mirror = judge({**truth, 'theta': -truth['theta']}, truth, 0.1)
        self.assertTrue(mirror['right'])
        self.assertFalse(mirror['sign'])
        large = judge({**truth, 'a_p': 1.2 * truth['a_p']}, truth, 0.1)
        self.assertTrue(large['pose'])
        self.assertFalse(large['right'])
        high = judge({**truth, 'z_p': truth['z_p'] + 20.}, truth, 0.1)
        self.assertFalse(high['pose'])


class TestMakeScreenshots(unittest.TestCase):

    def test_the_guides_show_the_pictures_that_it_makes(self):
        load('make_screenshots')            # does not do its work
        source = (TOOLS / 'make_screenshots.py').read_text(encoding='utf-8')
        for page, names in (('lmtool', ('Image', 'Particles', 'Profile',
                                        'Fit')),
                            ('ecolitool', ('image', 'fit', 'tracks'))):
            text = (ROOT / 'docs' / f'{page}.rst').read_text(encoding='utf-8')
            for name in names:
                with self.subTest(page=page, name=name):
                    self.assertIn(name.lower(), source)
                    picture = (f'lmtool/LMTool_{name}Widget.png'
                               if page == 'lmtool' else
                               f'tutorials/ecolitool_{name}.png')
                    self.assertIn(picture, text)
                    self.assertTrue((ROOT / 'docs' / picture).is_file())


if __name__ == '__main__':  # pragma: no cover
    unittest.main()

try:
    _examples = load('make_ecoli_examples')
except ImportError:                                  # pragma: no cover
    _examples = None            # the model needs Numba


class TestBenchmarkTracks(unittest.TestCase):

    def test_the_score(self):
        tool = load('benchmark_tracks')
        truth = pd.DataFrame([{'frame': frame, 'cell': cell,
                               'x_p': 100. + 200. * cell, 'y_p': 200.,
                               'z_p': -120., 'a_p': 0.45, 'l_p': 2.,
                               'n_p': 1.36, 'theta': 0.4, 'phi': 0.2}
                              for cell in range(2) for frame in range(2)])
        tracks = truth.rename(columns={'cell': 'particle'})
        score = tool.score(tracks, truth)
        self.assertEqual([score[name] for name in
                          ('found', 'false', 'breaks', 'sign', 'l_p')],
                         [1., 0., 0., 1., 0.])
        tracks.loc[1, ['particle', 'theta']] = 7, -0.4
        tracks.loc[3, 'x_p'] += 60.
        score = tool.score(tracks, truth)
        self.assertEqual([score[name] for name in
                          ('found', 'false', 'breaks')], [0.75, 1., 1.])
        self.assertAlmostEqual(score['sign'], 2. / 3.)


class TestMakeReconstructionFigures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tool = load('make_reconstruction_figures')

    def test_main_writes_the_figures_of_the_guide(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(self.tool, 'DIRECTORY', Path(folder)), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.tool.main()
            made = {path.name: Image.open(path).size
                    for path in Path(folder).iterdir()}
        guide = (ROOT / 'docs' / 'reconstruction.rst').read_text('utf-8')
        for name, size in made.items():
            self.assertIn(f'images/{name}', guide)
            shipped = ROOT / 'docs' / 'images' / name
            self.assertEqual(Image.open(shipped).size, size)

    def test_the_aggregate_is_that_of_the_guide(self):
        guide = (ROOT / 'docs' / 'reconstruction.rst').read_text('utf-8')
        for place in self.tool.PLACES:
            text = ', '.join(f'{value:g}' for value in place)
            self.assertIn(text, guide.replace('0., 0., 12.', '0, 0, 12')
                          .replace('13.)', '13)'))


@unittest.skipIf(_examples is None, 'numba is not available')
class TestMakeEColiExamples(unittest.TestCase):

    def test_importing_does_not_write_the_images(self):
        for name in _examples.EXAMPLES:
            path = _examples.DIRECTORY / f'{name}.png'
            before = path.stat().st_mtime_ns
            load('make_ecoli_examples')
            self.assertEqual(path.stat().st_mtime_ns, before)

    def test_the_images_are_what_the_script_makes(self):
        for seed, (name, cell) in enumerate(_examples.EXAMPLES.items()):
            path = _examples.DIRECTORY / f'{name}.png'
            shipped = np.asarray(Image.open(path))
            made = _examples.render(cell, seed)
            self.assertEqual(shipped.shape, made.shape)
            difference = np.abs(shipped.astype(int) - made.astype(int))
            # a pixel may differ by a level between platforms
            message = 'run python tools/make_ecoli_examples.py'
            self.assertLessEqual(difference.max(), 1, message)

    def test_the_cells_are_ones_that_the_model_computes(self):
        for cell in _examples.EXAMPLES.values():
            self.assertLessEqual(cell['a_p'] + cell['l_p'] / 2., 1.9)

    def test_main_writes_an_image_of_each_cell(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(_examples, 'DIRECTORY', Path(folder)), \
                    contextlib.redirect_stdout(io.StringIO()):
                _examples.main()
            names = sorted(path.name for path in Path(folder).iterdir())
        expected = sorted(f'{name}.png' for name in _examples.EXAMPLES)
        self.assertEqual(names, expected)
