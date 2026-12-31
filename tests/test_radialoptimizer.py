'''Tests for the fast fit of a sphere'''
import unittest

import numpy as np

from pylorenzmie.analysis import _fieldlines
from pylorenzmie.analysis import Hologram, Optimizer, RadialOptimizer
from pylorenzmie.analysis.RadialOptimizer import (Solution, VARIABLES,
                                                  distinct)
from pylorenzmie.theory import Dimer, DistortedLorenzMie, LorenzMie

SHAPE = 401, 421
TRUTH = np.array([210.3, 199.6, 160., 0.75, 1.45])
NOISE = 0.02


def make_model(cls=LorenzMie, **properties):
    model = cls()
    instrument = model.instrument
    instrument.wavelength, instrument.magnification = .447, .12
    instrument.n_m, instrument.noise = 1.34, NOISE
    model.properties = {**dict(zip(VARIABLES, TRUTH, strict=True)),
                        **properties}
    return model


def make_image(model, seed=0):
    model.coordinates = Hologram(np.ones(SHAPE)).flat_coordinates
    noise = np.random.default_rng(seed).normal(0., NOISE, SHAPE)
    return model.hologram().reshape(SHAPE) + noise


def values(result):
    return np.array([result[v] for v in VARIABLES], float)


def errors_of(result):
    return np.array([result['d' + v] for v in VARIABLES], float)


class TestDistinct(unittest.TestCase):

    def test_keeps_the_best(self):
        a = Solution(np.array([100., 1., 1.5]), 3.)
        b = Solution(np.array([101., 1.001, 1.501]), 2.)
        c = Solution(np.array([100., 1.3, 1.5]), 5.)
        bad = Solution(np.array([100., 2., 1.5]), np.inf)
        self.assertEqual([s.cost for s in distinct([a, b, c, bad])],
                         [2., 5.])


class TestSums(unittest.TestCase):

    def test_both_sources_agree(self):
        g = np.random.default_rng(0)
        x, y, b = g.normal(0., 10., (3, 5000))
        x[0] = y[0] = 0.                        # a pixel at the center
        for width, rings, sectors in ((1., 20, 1), (.5, 50, 24)):
            with self.subTest(sectors=sectors):
                sums = _fieldlines._sums_by_numpy(
                    x, y, b, width, rings, sectors)
                inside = np.hypot(x, y) < width * rings
                self.assertEqual(sums[0].sum(), inside.sum())
                self.assertAlmostEqual(sums[4].sum(), b[inside].sum())
                if _fieldlines.HAVE_NUMBA:
                    compiled = _fieldlines.sector_sums(
                        x, y, b, width, rings, sectors)
                    np.testing.assert_allclose(sums, compiled, atol=1e-9)


class TestRadialOptimizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.image = make_image(make_model())
        cls.start = [(TRUTH[2] * 1.01, TRUTH[3] * .99, TRUTH[4])]

    def setUp(self):
        self.optimizer = RadialOptimizer(make_model(), radius=50.)

    def optimize(self, image=None, optimizer=None):
        optimizer = optimizer or self.optimizer
        image = self.image if image is None else image
        return optimizer.optimize(image, 210.8, 199.2, self.start)

    def assert_right(self, result, sigmas=5.):
        errors = errors_of(result)
        difference = np.abs(values(result) - TRUTH)
        self.assertTrue(np.all(difference < sigmas * errors),
                        difference / errors)

    def test_finds_the_sphere(self):
        result = self.optimize()
        self.assertTrue(result.success)
        self.assert_right(result)
        self.assertAlmostEqual(result.redchi, 1., delta=0.1)
        self.assertAlmostEqual(result.noise, NOISE, delta=0.002)
        self.assertLess(abs(result.unexplained), 0.01)
        self.assertGreater(result.signal, 100.)

    def test_model_has_the_solution(self):
        result = self.optimize()
        properties = self.optimizer.model.properties
        np.testing.assert_allclose(values(properties), values(result))

    def test_agrees_with_optimizer(self):
        image = self.image[60:340, 70:350]
        model = make_model(x_p=TRUTH[0] - 70., y_p=TRUTH[1] - 60.)
        other = Optimizer(model).optimize(Hologram(image))
        result = self.optimizer.optimize(image, 140.8, 139.2, self.start)
        difference = np.abs(values(result) - values(other))
        errors = errors_of(other)
        self.assertTrue(np.all(difference < 3. * errors),
                        difference / errors)

    def test_errors_are_right(self):
        # a bias, or errors that are too small, make this large
        pulls = []
        for seed in range(12):
            result = self.optimize(make_image(make_model(), seed))
            errors = errors_of(result)
            pulls.append((values(result) - TRUTH) / errors)
        width = np.sqrt(np.mean(np.square(pulls), axis=0))
        self.assertTrue(np.all((width > .4) & (width < 2.)), width)

    def test_hologram_is_that_of_the_model(self):
        for angle in (0., 0.7):
            for cls, more in ((LorenzMie, {}),
                              (DistortedLorenzMie, dict(spherical=1.5))):
                with self.subTest(angle=angle, model=cls.__name__):
                    model = make_model(cls, polarization=angle, **more)
                    optimizer = RadialOptimizer(model, radius=50.)
                    optimizer.load(self.image, *TRUTH[:2])
                    x, y, *_ = optimizer.data
                    model.coordinates = np.vstack([x, y])
                    image = optimizer.hologram(TRUTH)
                    self.assertLess(abs(image - model.hologram()).max(), 2e-4)

    def test_spherical_aberration_and_polarization(self):
        model = make_model(
            DistortedLorenzMie, spherical=1.5, polarization=0.7)
        optimizer = RadialOptimizer(model, radius=50.)
        self.assert_right(self.optimize(make_image(model), optimizer))

    def test_the_field_of_a_sphere(self):
        for kwargs in ({}, {'spherical': 1.5}):
            model = make_model(DistortedLorenzMie if kwargs else LorenzMie,
                               **kwargs)
            model.instrument.polarization = .4
            optimizer = RadialOptimizer(model)
            field = optimizer.field(TRUTH[2:], 90.)
            y, x = np.mgrid[:SHAPE[0]:7, :SHAPE[1]:7].astype(float)
            dx, dy = x.ravel() - TRUTH[0], y.ravel() - TRUTH[1]
            near = np.hypot(dx, dy) < 90.
            dx, dy = dx[near], dy[near]
            image = optimizer.record(field(dx, dy), dx, dy, TRUTH[2])
            model.coordinates = np.vstack([x.ravel(), y.ravel()])[:, near]
            expected = model.hologram()
            np.testing.assert_allclose(image, expected, atol=2e-3)

    def test_the_aberration_can_be_changed(self):
        image = make_image(make_model(DistortedLorenzMie, spherical=1.5))
        optimizer = RadialOptimizer(make_model(DistortedLorenzMie), radius=50.)
        optimizer.load(image, *TRUTH[:2])
        costs = []
        for spherical in (0., 1.5):
            optimizer.spherical = spherical
            self.assertEqual(optimizer.spherical, spherical)
            costs.append(optimizer.fit_profile(TRUTH[2:]).cost)
        self.assertLess(costs[1], costs[0])
        self.assertEqual(self.optimizer.spherical, 0.)
        with self.assertRaises(TypeError):
            self.optimizer.spherical = 1.

    def test_not_radial(self):
        for name in 'coma', 'astigmatism':
            with self.subTest(name), self.assertRaises(ValueError):
                RadialOptimizer(make_model(DistortedLorenzMie,
                                           **{name: 1.}))

    def test_needs_a_sphere(self):
        with self.assertRaises(TypeError):
            RadialOptimizer(LorenzMie(particle=Dimer()))

    def test_leaves_out_what_is_not_finite(self):
        image = self.image.copy()
        image[:, 260:] = np.nan
        result = self.optimize(image)
        self.assert_right(result)
        self.assertLess(result.npix, 260 * SHAPE[0])

    def test_near_the_edge(self):
        image = self.image[:, 190:]
        result = self.optimizer.optimize(image, 20.8, 199.2, self.start)
        result.x_p += 190.
        self.assert_right(result)

    def test_too_few_pixels(self):
        with self.assertRaises(ValueError):
            self.optimizer.load(self.image, -500., 200.)

    def test_no_starts(self):
        result = self.optimizer.optimize(self.image, 210., 200., [])
        self.assertFalse(result.success)
        self.assertEqual(self.optimizer.solutions, [])

    def test_neighbors_differ_by_a_wavelength(self):
        def delay(a, n):
            return 2. * a * (n - 1.34) / .447

        for _, a, n in self.optimizer.neighbors([300., 1.5, 1.5]):
            self.assertAlmostEqual(abs(delay(a, n) - delay(1.5, 1.5)), 1.)

    def test_search_leaves_the_wrong_solution(self):
        truth = 250., 2.5, 1.5
        model = make_model(z_p=truth[0], a_p=truth[1], n_p=truth[2])
        image = make_image(model)
        wrong = 1.34 + (2.5 * .16 + .447 / 2.) / 2.75
        self.optimizer.load(image, *TRUTH[:2])
        near = self.optimizer.fit_profile([250., 2.75, wrong], wide=True)
        self.assertGreater(abs(near.values[1] - truth[1]), .05)
        self.assertGreater(self.optimizer.unexplained(near.values), .02)
        best = self.optimizer.search([near.values])[0]
        np.testing.assert_allclose(best.values, truth, rtol=.005)

    def test_record_can_be_overridden(self):

        class Weak(RadialOptimizer):
            def record(self, field, dx, dy, z_p):
                image = super().record(field, dx, dy, z_p)
                return 1. + .8 * (image - 1.)

        image = 1. + .8 * (self.image - 1.)
        result = self.optimize(image, Weak(make_model(), radius=50.))
        self.assert_right(result)

    def test_the_steps_of_a_fit(self):
        # what optimize does, for a program that fits several views at once
        optimizer = self.optimizer.load(self.image, 210.8, 199.2)
        found = optimizer.search(self.start)[0]
        solution = optimizer.fit([210.8, 199.2, *found.values])
        solution = optimizer.refine(solution.values)
        result = self.optimize()
        np.testing.assert_allclose(solution.values, values(result), rtol=1e-6)
        noise = optimizer.noise(solution.values)
        self.assertAlmostEqual(noise, result.noise)
        self.assertAlmostEqual(optimizer.uncertainty(solution.values)[1],
                               noise)

    def test_derivatives(self):
        optimizer = self.optimizer.load(self.image, *TRUTH[:2])
        residuals, derivatives = optimizer.linearize(TRUTH)
        moved = TRUTH + [0., 0., .1, 0., 0.]
        change = optimizer.linearize(moved)[0] - residuals
        np.testing.assert_allclose(-change, .1 * derivatives[2], atol=1e-4)

    def test_data_without_noise(self):
        model = make_model()
        model.coordinates = Hologram(np.ones(SHAPE)).flat_coordinates
        result = self.optimize(model.hologram().reshape(SHAPE))
        np.testing.assert_allclose(values(result), TRUTH, rtol=1e-3)


if __name__ == '__main__':
    unittest.main()
