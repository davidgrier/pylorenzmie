'''Tests of the fast fit of rod-like cells.'''
import unittest

import numpy as np
import pytest

from pylorenzmie.analysis.FastCapsuleEstimator import (
    FastCapsuleEstimator, _Model)
from pylorenzmie.reconstruction import RayleighSommerfeld
from pylorenzmie.theory import Instrument

SIZE = 161
TRUTH = {'x_p': 82., 'y_p': 78., 'z_p': 90., 'a_p': 0.45, 'l_p': 1.9,
         'n_p': 1.365, 'theta': 0.4, 'phi': 0.7}


class TestDerivatives(unittest.TestCase):

    def test_they_agree_with_differences(self):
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
