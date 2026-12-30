import unittest

import numpy as np
import pandas as pd

from pylorenzmie.analysis import Hologram, MotionBlur
from pylorenzmie.analysis.MotionBlur import blurred
from pylorenzmie.theory import LorenzMie, Sphere
from pylorenzmie.theory.Instrument import Instrument

INSTRUMENT = Instrument(wavelength=0.447, magnification=0.12, n_m=1.34)
SIZE, X, Y, Z = 321, 160.3, 159.6, 700.
NOISE = 0.02


def hologram() -> np.ndarray:
    '''Hologram of a sphere that does not move, without noise'''
    model = LorenzMie()
    model.instrument.wavelength = INSTRUMENT.wavelength
    model.instrument.magnification = INSTRUMENT.magnification
    model.instrument.n_m = INSTRUMENT.n_m
    model.coordinates = Hologram(np.ones((SIZE, SIZE))).flat_coordinates
    sphere = model.single(Sphere)
    sphere.x_p, sphere.y_p, sphere.z_p = X, Y, Z
    sphere.a_p, sphere.n_p = 0.5, 1.6
    return model.hologram().reshape(SIZE, SIZE)


class TestBlurred(unittest.TestCase):

    def test_average_over_the_path(self):
        y, x = np.mgrid[:80, :90]

        def spot(dx, dy):
            return 1. + np.exp(-((x - 45. - dx) ** 2
                                 + (y - 40. - dy) ** 2) / 50.)

        path = (np.arange(400) + 0.5) / 400. - 0.5
        average = np.mean([spot(6. * t, -3. * t) for t in path], axis=0)
        result = blurred(spot(0., 0.), 6., -3.)
        np.testing.assert_allclose(result, average, atol=1e-5)

    def test_no_motion(self):
        image = np.random.default_rng(0).normal(1., .1, (20, 31))
        np.testing.assert_allclose(blurred(image, 0., 0.), image, atol=1e-12)


class TestMotionBlur(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.still = hologram()

    def setUp(self):
        self.blur = MotionBlur(INSTRUMENT, rings=5.)

    def image(self, length, angle, seed=0):
        dx, dy = length * np.cos(angle), length * np.sin(angle)
        moving = blurred(self.still, dx, dy)
        rng = np.random.default_rng(seed)
        return moving + rng.normal(0., NOISE, moving.shape)

    def particles(self):
        return pd.DataFrame(dict(x_p=[X], y_p=[Y], z_p=[Z]))

    def test_displacement_and_direction(self):
        for length, angle in ((5., 0.4), (8., 2.2), (10., np.pi / 2.)):
            with self.subTest(length=length, angle=angle):
                image = self.image(length, angle)
                b = self.blur.measure(image, X + 0.8, Y - 0.6, Z)
                self.assertAlmostEqual(b.displacement, length, delta=0.4)
                self.assertAlmostEqual(b.direction, angle, delta=0.06)
                self.assertLess(b.pvalue, 1e-6)
                self.assertAlmostEqual(b.x_p, X, delta=0.05)
                self.assertAlmostEqual(b.y_p, Y, delta=0.05)

    def test_opposite_motion_is_the_same(self):
        one = self.blur.measure(self.image(6., 0.5), X, Y, Z)
        two = self.blur.measure(self.image(6., 0.5 + np.pi), X, Y, Z)
        self.assertAlmostEqual(one.direction, two.direction, places=6)

    def test_still_particle(self):
        '''What is left is due to the polarization of the light'''
        b = self.blur.measure(self.still, X, Y, Z)
        self.assertLess(b.displacement, 1.7)
        self.assertGreater(b.blur_c, 0.)
        self.assertAlmostEqual(b.blur_s, 0., delta=0.05)

    def test_uncertainty(self):
        b = pd.DataFrame([self.blur.measure(self.image(3., 1., seed), X, Y, Z)
                          for seed in range(24)])
        self.assertLess(b.blur_s.std() / b.dblur.mean(), 1.6)
        self.assertGreater(b.blur_s.std() / b.dblur.mean(), 0.6)

    def test_missing_pixels(self):
        image = self.image(6., 0.5)
        image[150:158, 40:90] = np.nan
        b = self.blur.measure(image, X, Y, Z)
        self.assertAlmostEqual(b.displacement, 6., delta=0.5)

    def test_edge_of_the_image(self):
        b = self.blur.measure(self.still[:, 100:], X - 100., Y, Z)
        self.assertTrue(np.isnan(b.displacement))
        self.assertEqual(b.y_p, Y)

    def test_fits_that_fail(self):
        nothing = self.blur.measure(np.full((SIZE, SIZE), np.nan), X, Y, Z)
        self.assertTrue(np.isnan(nothing.displacement))
        noise = np.random.default_rng(0).normal(1., .02, (SIZE, SIZE))
        self.assertIn('displacement', self.blur.measure(noise, X, Y, Z))

    def test_background(self):
        image = self.image(4., 1.)
        b = self.blur.measure(image, X, Y, Z)
        self.blur.background = (b.blur_c, b.blur_s)
        b = self.blur.measure(image, X, Y, Z)
        self.assertAlmostEqual(b.displacement, 0., places=6)

    def test_radius(self):
        k = INSTRUMENT.wavenumber()
        r = self.blur.radius(Z)
        self.assertAlmostEqual(k * (np.hypot(r, Z) - Z), 10. * np.pi)
        self.assertLess(self.blur.radius(Z, rings=2.), r)

    def test_analyze(self):
        image = np.hstack([self.image(6., 0.5), self.image(6., 0.5, 1)])
        columns = dict(x_p=[X, X + SIZE], y_p=Y, z_p=Z, name=['a', 'b'])
        particles = pd.DataFrame(columns, index=[7, 3])
        table = self.blur.analyze(image, particles)
        self.assertEqual(list(table.index), [7, 3])
        self.assertEqual(list(table.name), ['a', 'b'])
        self.assertTrue(table.isolated.all())
        np.testing.assert_allclose(table.displacement, 6., atol=0.5)
        self.assertNotIn('displacement', particles)
        self.blur.isolation = 3.
        self.assertFalse(self.blur.analyze(image, particles).isolated.any())

    def test_analyze_one_or_none(self):
        self.assertTrue(self.blur.analyze(self.still,
                                          self.particles()).isolated.all())
        none = self.blur.analyze(self.still, self.particles().iloc[:0])
        self.assertEqual(len(none), 0)
        self.assertIn('pvalue', none)
        self.assertEqual(self.blur.combine(none)['count'], 0)


class TestStatistics(unittest.TestCase):
    '''What is made of the measurements, with made-up measurements'''

    TIME = 2e-3

    def setUp(self):
        self.blur = MotionBlur(INSTRUMENT)
        self.rng = np.random.default_rng(3)

    def table(self, count=120, time=TIME, constant=(6., -3.)):
        speed = np.repeat(self.rng.uniform(50., 700., count // 4), 4)
        angle = self.rng.normal(1.2, 0.05, count)
        square = (speed * time / INSTRUMENT.magnification) ** 2
        c = square * np.cos(2. * angle) + constant[0]
        s = square * np.sin(2. * angle) + constant[1]
        return pd.DataFrame(dict(
            blur_c=c + self.rng.normal(0., 2., count),
            blur_s=s + self.rng.normal(0., 2., count),
            dblur=2.,
            v_x=speed * np.cos(angle),
            v_y=speed * np.sin(angle),
            particle=np.arange(count) // 4))

    def shared(self, blur_c, count):
        return pd.DataFrame(dict(
            blur_c=self.rng.normal(blur_c, 2., count),
            blur_s=self.rng.normal(0., 2., count),
            dblur=2.))

    def test_combine_finds_what_one_does_not_show(self):
        table = self.shared(1.5, 100)
        b = self.blur.combine(table)
        self.assertLess(b.pvalue, 1e-4)
        self.assertAlmostEqual(b.blur_c, 1.5, delta=0.7)
        self.assertEqual(b['count'], 100)

    def test_combine_resists_outliers(self):
        table = self.shared(9., 60)
        table.loc[:4, ['blur_c', 'blur_s', 'dblur']] = -300., -300., 0.4
        b = self.blur.combine(table)
        self.assertAlmostEqual(b.blur_c, 9., delta=1.5)
        self.assertAlmostEqual(b.blur_s, 0., delta=1.5)

    def test_combine_leaves_out_neighbors(self):
        table = pd.DataFrame(dict(
            blur_c=[4., 100., np.nan],
            blur_s=0.,
            dblur=[1., 1., np.nan],
            isolated=[True, False, True]))
        b = self.blur.combine(table)
        self.assertEqual(b['count'], 1)
        self.assertAlmostEqual(b.displacement, 2.)

    def test_velocity(self):
        table = pd.DataFrame(dict(displacement=[5.], dblur=[2.]))
        v = self.blur.velocity(table, 0.01)
        self.assertAlmostEqual(v.speed[0], 5. * 0.12 / 0.01)
        self.assertAlmostEqual(v.dspeed[0], 0.2 * 0.12 / 0.01)
        self.assertNotIn('speed', table)
        one = self.blur.velocity(table.iloc[0], 0.01)
        self.assertAlmostEqual(one.speed, 60.)
        for wrong in (0., -1., np.nan):
            with self.assertRaises(ValueError):
                self.blur.velocity(table, wrong)

    def test_exposure(self):
        found = self.blur.exposure(self.table())
        self.assertAlmostEqual(found.time / self.TIME, 1., delta=0.05)
        self.assertGreater(found.limit, found.time)
        self.assertLess(found.pvalue, 1e-6)
        self.assertAlmostEqual(found.background[0], 6., delta=1.5)
        self.assertAlmostEqual(found.background[1], -3., delta=1.5)
        self.assertEqual(found.count, 120)

    def test_exposure_does_not_depend_on_the_background_set(self):
        table = self.table()
        first = self.blur.exposure(table)
        self.blur.background = (5., 1.)
        less = table.assign(blur_c=table.blur_c - 5., blur_s=table.blur_s - 1.)
        second = self.blur.exposure(less)
        self.assertAlmostEqual(first.time, second.time)
        np.testing.assert_allclose(first.background, second.background)

    def test_blur_that_is_not_motion(self):
        '''A constant anisotropy does not give an exposure time'''
        found = self.blur.exposure(self.table(time=0., constant=(-9., 0.)))
        self.assertGreater(found.pvalue, 0.01)
        self.assertLess(found.limit, 0.3e-3)
        self.assertAlmostEqual(found.background[0], -9., delta=1.)

    def test_exposure_resists_outliers(self):
        table = self.table()
        table.loc[8:13, ['blur_c', 'blur_s', 'dblur']] = -300., -300., 0.4
        found = self.blur.exposure(table)
        self.assertAlmostEqual(found.time / self.TIME, 1., delta=0.1)

    def test_exposure_needs_particles(self):
        with self.assertRaises(ValueError):
            self.blur.exposure(self.table().iloc[:8])
        one_each = self.table().drop(columns='particle')
        self.assertEqual(self.blur.exposure(one_each).count, 120)


if __name__ == '__main__':
    unittest.main()
