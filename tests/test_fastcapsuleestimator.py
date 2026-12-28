'''Tests of the fast fit of rod-like cells.'''
import unittest
from unittest import mock

import numpy as np
import pytest

from pylorenzmie.analysis.FastCapsuleEstimator import (
    FastCapsuleEstimator, _Model)
from pylorenzmie.reconstruction import RayleighSommerfeld
from pylorenzmie.theory import Instrument

SIZE = 161
TRUTH = {'x_p': 82., 'y_p': 78., 'z_p': 90., 'a_p': 0.45, 'l_p': 1.9,
         'n_p': 1.365, 'theta': 0.4, 'phi': 0.7}


MODULE = 'pylorenzmie.analysis.FastCapsuleEstimator'


class TestDerivatives(unittest.TestCase):

    def test_the_compiled_ones_agree_with_differences(self):
        pytest.importorskip('numba')
        self.compare_with_differences()

    def test_those_without_numba_agree_with_differences(self):
        with mock.patch(f'{MODULE}._compiled', None):
            self.compare_with_differences()

    def test_the_compiled_transform_is_that_of_numpy(self):
        pytest.importorskip('numba')
        optics = RayleighSommerfeld(Instrument(wavelength=0.45,
                                               magnification=0.12,
                                               n_m=1.34))
        model = _Model(optics,
                       optics.region(np.ones((SIZE, SIZE)), (80., 80.)))
        for shape in ((.46, 1.9, .03, .4, .7), (.6, 0., .05, -1.57, 2.),
                      (1., 6., .1, 0., 0.), (.2, 1., .01, 1.2, -1.)):
            p = np.array([0., 0., 10., *shape, 0.])
            with self.subTest(shape=shape):
                fast = model.forms(p, model.q, model.qsq, True)
                with mock.patch(f'{MODULE}._compiled', None):
                    slow = model.forms(p, model.q, model.qsq, True)
                for n, form in slow.items():
                    size = max(np.abs(form).max(), 1e-3)
                    limit = 1e-7 if n == -1 else 3e-3
                    self.assertLess(np.abs(form - fast[n]).max(), limit*size)

    def compare_with_differences(self):
        instrument = Instrument(wavelength=0.64,
                                magnification=0.173,
                                n_m=1.33,
                                polarization=0.3)
        optics = RayleighSommerfeld(instrument)
        region = optics.region(np.ones((SIZE, SIZE)), (80., 80.))
        model = _Model(optics, region)
        p = np.array([.2, -.1, -14., .45, 1.9, .035, .4, .7, 1.2])
        rows = model.evaluate(p, np.arange(9))[1]
        for n, row in enumerate(rows):
            step = np.zeros(9)
            step[n] = 1e-4
            slope = (model.evaluate(p + step)[0] -
                     model.evaluate(p - step)[0]) / 2e-4
            with self.subTest(n=n):
                # the edge of the region moves with z_p, and is left out
                limit = 0.03 if n == 2 else 2e-3
                self.assertLess(np.std(row - slope), limit * np.std(slope))


class TestFastCapsuleEstimator(unittest.TestCase):

    def setUp(self):
        pytest.importorskip('numba')
        from pylorenzmie.theory.AberratedTMatrixLorenzMie import (
            AberratedTMatrixLorenzMie)
        self.instrument = Instrument(wavelength=0.64,
                                     magnification=0.173,
                                     n_m=1.33)
        self.model = AberratedTMatrixLorenzMie(
            coordinates=AberratedTMatrixLorenzMie.meshgrid((SIZE, SIZE)),
            instrument=self.instrument)

    def image(self, **changes):
        self.model.properties = {**TRUTH, 'spherical': 1.5, **changes}
        noise = np.random.default_rng(3).normal(0., 0.01, (SIZE, SIZE))
        return self.model.hologram().reshape(SIZE, SIZE) + noise

    def check(self, fit, **changes):
        truth = {**TRUTH, **changes}
        self.assertAlmostEqual(fit.x_p, truth['x_p'], delta=0.5)
        self.assertAlmostEqual(fit.y_p, truth['y_p'], delta=0.5)
        self.assertAlmostEqual(fit.z_p, truth['z_p'], delta=4.)
        self.assertAlmostEqual(fit.a_p, truth['a_p'], delta=0.05)
        self.assertAlmostEqual(fit.l_p, truth['l_p'], delta=0.2)
        self.assertAlmostEqual(fit.theta, truth['theta'], delta=0.06)
        self.assertAlmostEqual(fit.phi, truth['phi'], delta=0.03)

    def test_a_cell_on_either_side(self):
        for z_p, theta in ((90., 0.4), (-120., 0.4), (-120., -0.4)):
            with self.subTest(z_p=z_p, theta=theta):
                image = self.image(z_p=z_p, theta=theta)
                fit = FastCapsuleEstimator(self.instrument).estimate(
                    image, (81., 79.))
                self.check(fit, z_p=z_p, theta=theta)
                self.assertAlmostEqual(fit.spherical, 1.5, delta=0.3)
                self.assertGreater(fit.dchi2, 100.)
                self.assertLess(fit.unexplained, 0.1)

    def test_what_is_known_is_held(self):
        shape = {name: TRUTH[name] for name in ('a_p', 'l_p', 'n_p')}
        fit = FastCapsuleEstimator(self.instrument,
                                   spherical=1.5,
                                   shape=shape).estimate(self.image(),
                                                         (82., 78.))
        self.check(fit)
        self.assertEqual(fit.spherical, 1.5)
        for name, value in shape.items():
            self.assertAlmostEqual(fit[name], value)

    def test_a_part_of_the_shape_is_held(self):
        fit = FastCapsuleEstimator(self.instrument,
                                   shape={'a_p': 0.45}).estimate(
            self.image(), (82., 78.))
        self.check(fit)
        self.assertEqual(fit.a_p, 0.45)
        self.assertNotEqual(fit.l_p, FastCapsuleEstimator.typical['l_p'])

    def test_the_mirror_has_the_opposite_tilt(self):
        fit = FastCapsuleEstimator(self.instrument).estimate(self.image(),
                                                             (82., 78.))
        self.assertAlmostEqual(fit.attrs['mirror']['theta'], -fit.theta)

    def test_a_cell_that_moves_and_turns_is_followed(self):
        poses = [{'x_p': 60. + 12.*n,
                  'y_p': 70. + 5.*n,
                  'z_p': -100. + 4.*n,
                  'theta': 0.4 - 0.2*n,
                  'phi': 0.7 + 0.3*n} for n in range(4)]
        shape = {name: TRUTH[name] for name in ('a_p', 'l_p', 'n_p')}
        estimator = FastCapsuleEstimator(self.instrument,
                                         spherical=1.5,
                                         shape=shape)
        images = [self.image(**pose) for pose in poses]
        fits = list(estimator.follow(images, poses[0]))
        self.assertEqual(len(fits), 4)
        for fit, pose in zip(fits, poses, strict=True):
            self.assertLess(np.hypot(fit.x_p - pose['x_p'],
                                     fit.y_p - pose['y_p']), 0.7)
            self.assertAlmostEqual(np.sin(fit.phi - pose['phi']), 0., delta=.05)
            self.assertAlmostEqual(abs(fit.theta),
                                   abs(pose['theta']),
                                   delta=0.07)

    def test_following_ends_where_the_image_does(self):
        start = {**TRUTH, 'x_p': 200.}
        estimator = FastCapsuleEstimator(self.instrument)
        self.assertEqual(list(estimator.follow([self.image()], start)), [])

    def test_the_hologram_is_that_of_the_model(self):
        pytest.importorskip('numba')
        image = FastCapsuleEstimator(self.instrument).hologram(
            {**TRUTH, 'spherical': 1.5}, (SIZE, SIZE))
        self.assertGreater(np.std(image), 0.015)
        # what is left is the noise of 0.01
        self.assertLess(np.std(self.image() - image), 0.0103)

    def test_a_known_pose_needs_no_search(self):
        estimator = FastCapsuleEstimator(self.instrument, spherical=1.5)
        near = {**TRUTH, 'z_p': TRUTH['z_p'] - 4., 'theta': TRUTH['theta'] + .1}
        center = (TRUTH['x_p'], TRUTH['y_p'])
        fit = estimator.estimate(self.image(), center, near, search=False)
        self.assertAlmostEqual(fit.z_p, TRUTH['z_p'], delta=3.)
        self.assertAlmostEqual(fit.l_p, TRUTH['l_p'], delta=0.15)
        self.assertGreater(fit.attrs['covariance']['l_p']['l_p'], 0.)
        with self.assertRaisesRegex(ValueError, 'needs near'):
            estimator.estimate(self.image(), center, search=False)

    def test_noise_is_not_like_a_cell(self):
        noise = np.random.default_rng(2).normal(1., 0.02, (SIZE, SIZE))
        estimator = FastCapsuleEstimator(self.instrument, spherical=1.5)
        with self.assertRaisesRegex(ValueError, 'like a cell'):
            estimator.estimate(noise, (80., 80.), least=0.1)

    def test_it_can_be_stopped(self):
        def stop():
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            FastCapsuleEstimator(self.instrument,
                                 check=stop).estimate(self.image(), (82., 78.))

    def test_the_sign_of_no_tilt_is_unknown(self):
        fit = FastCapsuleEstimator(self.instrument).estimate(
            self.image(theta=0.), (82., 78.))
        self.assertLess(fit.dchi2, 20.)

    def test_a_cell_outside_of_the_image(self):
        with self.assertRaises(ValueError):
            FastCapsuleEstimator(self.instrument).estimate(
                np.ones((SIZE, SIZE)), (-45., 80.))


if __name__ == '__main__':
    unittest.main()
