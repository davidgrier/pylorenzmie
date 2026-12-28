'''Tests of the Rayleigh-Sommerfeld reconstruction.'''
import unittest

import numpy as np

from pylorenzmie.reconstruction import RayleighSommerfeld
from pylorenzmie.theory import Instrument, LorenzMie, Sphere

SIZE = 201
CENTER = (100., 100.)


class TestRayleighSommerfeld(unittest.TestCase):

    def setUp(self):
        self.instrument = Instrument(wavelength=0.64,
                                     magnification=0.135,
                                     n_m=1.33)
        self.optics = RayleighSommerfeld(self.instrument)

    def hologram(self, height, places=(CENTER,)):
        '''Small spheres at a height [um].'''
        spheres = [Sphere(a_p=0.15,
                          n_p=1.42,
                          x_p=x,
                          y_p=y,
                          z_p=height / 0.135) for x, y in places]
        model = LorenzMie(coordinates=LorenzMie.meshgrid((SIZE, SIZE)),
                          particle=spheres if len(spheres) > 1 else spheres[0],
                          instrument=self.instrument)
        return model.hologram().reshape(SIZE, SIZE)

    def test_the_focus_is_on_the_particle(self):
        for height in (8., 15., 25., -8., -15., -25.):
            with self.subTest(height=height):
                region = self.optics.region(self.hologram(height), CENTER)
                place = self.optics.locate(region)
                self.assertAlmostEqual(place.z_p * 0.135, height, delta=0.6)
                self.assertAlmostEqual(place.x_p, 100., delta=0.3)
                self.assertAlmostEqual(place.y_p, 100., delta=0.3)

    def test_the_azimuth_of_a_pair(self):
        for phi in (-1.2, -0.4, 0.5, 1.3):
            with self.subTest(phi=phi):
                dx, dy = 3.5 * np.cos(phi), 3.5 * np.sin(phi)
                image = self.hologram(12., ((100. + dx, 100. + dy),
                                            (100. - dx, 100. - dy)))
                place = self.optics.locate(self.optics.region(image, CENTER))
                self.assertAlmostEqual(np.sin(place.phi - phi), 0., delta=0.05)
                self.assertGreater(place.aspect, 1.3)

    def test_the_focal_plane_is_the_hologram(self):
        region = self.optics.region(self.hologram(12.), CENTER)
        middle = np.hypot(region.axis, region.axis[:, None]) < 5.
        wave = self.optics.field(region, [0.])[0]
        self.assertLess(np.std((wave.real - region.data)[middle]),
                        0.1 * np.std(region.data[middle]))

    def test_deconvolution_removes_the_haze(self):
        region = self.optics.region(self.hologram(14.), CENTER)
        heights = np.arange(6., 22., 0.25)
        before = np.abs(self.optics.field(region, heights))**2
        after = self.optics.deconvolve(region, heights)
        self.assertEqual(before.shape, after.shape)
        n = np.unravel_index(after.argmax(), after.shape)
        self.assertAlmostEqual(heights[n[0]], 14., delta=0.8)
        # the inverse of the number of voxels that hold the light
        focus = [np.sum(v**2) / np.sum(v)**2
                 for v in (before, np.clip(after, 0., None))]
        self.assertGreater(focus[1], 3. * focus[0])

    def test_the_edge_and_bad_pixels_are_not_usable(self):
        image = self.hologram(12.)
        image[95:98, 100] = np.nan
        region = self.optics.region(image, (10., 100.))
        self.assertTrue(np.all(np.isfinite(region.data)))
        size = self.instrument.magnification
        x = region.center[0] + region.axis / size
        self.assertFalse(region.usable[:, x < -1.].any())
        self.assertTrue(region.usable.any())
        whole = self.optics.region(self.hologram(12.), CENTER).usable
        holes = self.optics.region(image, CENTER).usable
        self.assertLess(holes.sum(), whole.sum())
        with self.assertRaises(ValueError):
            self.optics.region(image, (900., 100.))


if __name__ == '__main__':
    unittest.main()
