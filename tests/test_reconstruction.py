'''Tests of the Rayleigh-Sommerfeld reconstruction.'''
import unittest

import numpy as np
from scipy.ndimage import maximum_filter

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

    def test_the_heights_can_be_even_or_not(self):
        region = self.optics.region(self.hologram(14.), CENTER)
        even = np.arange(4., 40.1, 0.5)
        waves = self.optics.field(region, even)
        some = [0, 1, 7, 40, 72]
        alone = self.optics.field(region, even[some])
        self.assertLess(np.abs(waves[some] - alone).max(),
                        1e-12 * np.abs(alone).max())
        threads = RayleighSommerfeld(self.instrument, workers=2)
        np.testing.assert_allclose(threads.field(region, even), waves)

    def test_objects_are_found_in_a_whole_image(self):
        # the patterns overlap, and the objects are on both sides
        places = [(60., 70., 100.), (150., 90., -130.), (110., 170., 160.)]
        size = 0.12
        instrument = Instrument(wavelength=0.45, magnification=size, n_m=1.34)
        model = LorenzMie(coordinates=LorenzMie.meshgrid((200, 220)),
                          instrument=instrument)
        image = np.ones((200, 220))
        for x, y, z in places:
            model.particle = Sphere(a_p=0.3, n_p=1.4, x_p=x, y_p=y, z_p=z)
            image += model.hologram().reshape(image.shape) - 1.
        image += np.random.default_rng(0).normal(0., 0.02, image.shape)
        image[5, 5] = np.nan
        found = RayleighSommerfeld(instrument).find(image)
        self.assertGreaterEqual(len(found), 3)
        self.assertTrue(found['brightness'].is_monotonic_decreasing)
        for x, y, _ in places:
            away = np.hypot(found['x_p'][:3] - x, found['y_p'][:3] - y)
            self.assertLess(away.min() * size, 0.3)
        blank = 1. + np.random.default_rng(1).normal(0., 0.02, (200, 220))
        self.assertEqual(len(RayleighSommerfeld(instrument).find(blank)), 0)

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

    def test_a_volume_needs_evenly_spaced_heights(self):
        region = self.optics.region(self.hologram(14.), CENTER)
        for heights in ([14.], [12., 13., 16.]):
            with (self.subTest(heights=heights),
                  self.assertRaisesRegex(ValueError, 'evenly spaced')):
                self.optics.deconvolve(region, heights)

    def test_a_blank_hologram_has_no_object(self):
        region = self.optics.region(np.ones((200, 220)), CENTER)
        with self.assertRaisesRegex(ValueError, 'blank'):
            self.optics.locate(region)

    def test_the_parts_of_an_aggregate_are_found(self):
        # as in docs/reconstruction.rst: spheres at different heights
        places = np.array([(-1.2, -0.6, 11.5), (0., 0., 12.), (1.1, -0.3, 12.6),
                           (0.4, 1.2, 12.2), (-0.9, 0.9, 13.)])
        spheres = [Sphere(a_p=0.3,
                          n_p=1.42,
                          x_p=150. + x / 0.12,
                          y_p=150. + y / 0.12,
                          z_p=z / 0.12) for x, y, z in places]
        instrument = Instrument(wavelength=0.447, magnification=0.12, n_m=1.34)
        model = LorenzMie(coordinates=LorenzMie.meshgrid((301, 301)),
                          particle=spheres,
                          instrument=instrument)
        optics = RayleighSommerfeld(instrument, spacing=0.12)
        region = optics.region(model.hologram().reshape(301, 301),
                               (150., 150.))
        heights = np.arange(8., 16.1, 0.25)
        volume = optics.deconvolve(region, heights)
        above = volume.max(axis=0)
        peaks = (above == maximum_filter(above, 5)) & (above > 0.5)
        rows, cols = np.nonzero(peaks)
        self.assertEqual(len(rows), 5)
        for row, col in zip(rows, cols, strict=True):
            x, y = region.axis[col], region.axis[row]
            near = places[np.argmin(np.hypot(places[:, 0] - x,
                                             places[:, 1] - y))]
            self.assertLess(np.hypot(near[0] - x, near[1] - y), 0.12)
            height = heights[volume[:, row, col].argmax()]
            self.assertAlmostEqual(height, near[2], delta=0.3)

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
