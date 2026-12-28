import importlib.util
import unittest

import numpy as np

from pylorenzmie.analysis.CellLocalizer import CellLocalizer
from pylorenzmie.theory import Instrument

NOISE = 0.022
SIZE = 401


@unittest.skipUnless(importlib.util.find_spec('numba'), 'needs Numba')
class TestCellLocalizer(unittest.TestCase):

    @staticmethod
    def image(z_p, level=1., magnification=0.173, center=(200., 200.)):
        '''A noisy hologram of a cell on a background of that level.'''
        from pylorenzmie.theory.TMatrixLorenzMie import TMatrixLorenzMie
        instrument = Instrument(wavelength=0.64,
                                magnification=magnification,
                                n_m=1.3315)
        shape = (SIZE, SIZE)
        model = TMatrixLorenzMie(coordinates=TMatrixLorenzMie.meshgrid(shape),
                                 instrument=instrument)
        model.particle.properties = {'x_p': center[0], 'y_p': center[1],
                                     'z_p': z_p,
                                     'a_p': 0.45, 'l_p': 1.8, 'n_p': 1.39,
                                     'theta': 0.3, 'phi': 0.5}
        noise = np.random.default_rng(1).normal(size=shape)
        return level * model.hologram().reshape(shape) + NOISE * noise

    def radius(self, image):
        found = CellLocalizer().localize(image, maxfeatures=1)
        cell = found.iloc[0]
        np.testing.assert_allclose([cell.x_p, cell.y_p], 200., atol=5.)
        return max(cell.bbox[1:]) / 2.

    def test_the_box_reaches_as_far_as_the_fringes(self):
        # where the fringes sink below half of the noise
        for z_p, reach in ((30., 40.), (60., 40.), (100., 59.), (150., 81.)):
            with self.subTest(z_p=z_p):
                self.assertAlmostEqual(self.radius(self.image(z_p)),
                                       reach,
                                       delta=8.)

    def test_the_center_is_found_at_any_size_of_the_pixels(self):
        center = (190.5, 207.)
        for magnification in (0.065, 0.1, 0.173):
            for height in (-20., 15.):                  # [μm]
                with self.subTest(magnification=magnification, z=height):
                    image = self.image(height / magnification,
                                       magnification=magnification,
                                       center=center)
                    localizer = CellLocalizer()
                    localizer.magnification = magnification
                    found = localizer.localize(image, maxfeatures=3)
                    np.testing.assert_allclose(
                        found[['x_p', 'y_p']].iloc[0].to_numpy(dtype=float),
                        center,
                        atol=0.3 / magnification)
                    # one cell is one candidate
                    apart = np.hypot(found.x_p[1:] - center[0],
                                     found.y_p[1:] - center[1])
                    self.assertTrue(np.all(apart * magnification > 1.))
                    self.assertTrue(found.mass.is_monotonic_decreasing)

    def test_an_image_without_a_cell(self):
        found = CellLocalizer().localize(np.ones((101, 101)))
        self.assertEqual(len(found), 0)
        self.assertEqual(list(found.columns), ['x_p', 'y_p', 'bbox', 'mass'])

    def test_a_list_of_images(self):
        image = self.image(60.)
        found = CellLocalizer().localize([image, image], maxfeatures=1)
        self.assertEqual([len(one) for one in found], [1, 1])

    def test_the_level_of_the_background_does_not_matter(self):
        for level in (0.97, 1., 1.03):
            with self.subTest(level=level):
                radius = self.radius(self.image(60., level))
                self.assertAlmostEqual(radius, 40., delta=8.)

    def test_a_small_image(self):
        image = self.image(60.)[140:261, 140:261]
        cell = CellLocalizer().localize(image, maxfeatures=1).iloc[0]
        self.assertAlmostEqual(max(cell.bbox[1:]) / 2., 40., delta=10.)

    def test_an_image_that_never_becomes_quiet(self):
        y, x = np.indices((201, 201)) - 100.
        image = 1. + 0.5 * np.exp(-np.hypot(x, y) / 60.)
        radius = CellLocalizer()._radius(image, np.array([100., 100.]), 4)
        self.assertTrue(0. < radius < 160.)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
