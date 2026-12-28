import unittest
import warnings

import numpy as np

from pylorenzmie.theory import LorenzMie
from pylorenzmie.utilities import estimate_noise


class TestEstimateNoise(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        model = LorenzMie(coordinates=LorenzMie.meshgrid((300, 300)))
        model.particle.r_p = [150., 150., 200.]
        self.hologram = model.hologram().reshape(300, 300)

    def test_white_noise(self):
        for sigma in (0.01, 0.05, 0.2):
            with self.subTest(sigma=sigma):
                image = 1. + self.rng.normal(0., sigma, (300, 300))
                self.assertAlmostEqual(estimate_noise(image) / sigma,
                                       1.,
                                       delta=0.03)

    def test_the_fringes_of_a_hologram_are_not_noise(self):
        self.assertLess(estimate_noise(self.hologram), 1e-3)
        sigma = 0.05
        noisy = self.hologram + self.rng.normal(0., sigma, (300, 300))
        self.assertAlmostEqual(estimate_noise(noisy) / sigma, 1., delta=0.03)

    def test_a_small_bright_feature_does_not_change_it(self):
        image = 1. + self.rng.normal(0., 0.05, (300, 300))
        reference = estimate_noise(image)
        image[100:110, 100:110] += 5.
        self.assertAlmostEqual(estimate_noise(image) / reference,
                               1.,
                               delta=0.02)

    def test_a_gradient_is_not_noise(self):
        ramp = np.linspace(0.5, 1.5, 200)[None, :] * np.ones((200, 1))
        self.assertLess(estimate_noise(ramp), 1e-9)

    def test_scales_with_the_image(self):
        image = 1. + self.rng.normal(0., 0.05, (100, 100))
        self.assertAlmostEqual(estimate_noise(3. * image) /
                               estimate_noise(image), 3.)

    def test_pixels_that_are_not_finite_are_left_out(self):
        sigma = 0.05
        image = 1. + self.rng.normal(0., sigma, (300, 300))
        bad = self.rng.random(image.shape) < 0.01
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                spoiled = np.where(bad, value, image)
                with warnings.catch_warnings():
                    warnings.simplefilter('error')
                    estimate = estimate_noise(spoiled)
                self.assertAlmostEqual(estimate / sigma, 1., delta=0.03)

    def test_gray_levels_do_not_round_the_estimate(self):
        # the noise is near one gray level, of 100 for the background
        for sigma in (0.7, 0.9, 1.1, 1.3):
            for dtype in (np.float32, np.float64):
                with self.subTest(sigma=sigma, dtype=dtype):
                    noise = self.rng.normal(0., sigma, (400, 400))
                    image = np.round(100. + noise).astype(dtype) / 100
                    expected = np.sqrt(sigma**2 + 1. / 12.) / 100.
                    self.assertAlmostEqual(estimate_noise(image) / expected,
                                           1.,
                                           delta=0.04)

    def test_a_separation_sees_noise_that_neighbors_share(self):
        from scipy.ndimage import gaussian_filter
        noise = gaussian_filter(self.rng.normal(size=(400, 400)), 0.7)
        image = 1. + 0.02 * noise / noise.std()
        self.assertLess(estimate_noise(image), 0.013)
        self.assertAlmostEqual(estimate_noise(image, 3), 0.02, delta=0.001)

    def test_a_bad_separation_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'separation'):
            estimate_noise(np.ones((20, 20)), 0)
        with self.assertRaisesRegex(ValueError, 'at least 7'):
            estimate_noise(np.ones((6, 20)), 3)

    def test_an_image_without_finite_blocks_is_refused(self):
        image = np.ones((20, 20))
        image[::2] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            estimate_noise(image)

    def test_bad_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            estimate_noise(np.ones(10))
        with self.assertRaises(ValueError):
            estimate_noise(np.ones((2, 50)))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
