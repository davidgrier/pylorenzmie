import unittest
import numpy as np

from pylorenzmie.analysis.RadialMask import RadialMask


class TestRadialMask(unittest.TestCase):

    def setUp(self):
        self.shape = (101, 121)

    def test_seed_makes_the_mask_reproducible(self):
        a = RadialMask(shape=self.shape, fraction=0.3, seed=11)
        b = RadialMask(shape=self.shape, fraction=0.3, seed=11)
        np.testing.assert_array_equal(a(), b())
        self.assertFalse(np.array_equal(
            a(), RadialMask(shape=self.shape, fraction=0.3, seed=12)()))

    def test_output_shape(self):
        mask = RadialMask(shape=self.shape, fraction=0.5)
        self.assertEqual(mask().shape, self.shape)

    def test_output_dtype(self):
        mask = RadialMask(shape=self.shape, fraction=0.5)
        self.assertEqual(mask().dtype, bool)

    def test_non_square_shape(self):
        mask = RadialMask(shape=(61, 101), fraction=0.3)
        self.assertEqual(mask().shape, (61, 101))

    def test_center_excluded_at_low_fraction(self):
        '''For fraction < 0.5, the center pixel has p=0 and is never selected.'''
        h, w = self.shape
        mask = RadialMask(shape=self.shape, fraction=0.2)
        selected = 0
        for _ in range(20):
            mask.update()
            selected += int(mask()[h // 2, w // 2])
        self.assertEqual(selected, 0)

    def test_center_selected_at_high_fraction(self):
        '''For fraction >= 0.5, the center pixel has positive probability.'''
        h, w = self.shape
        mask = RadialMask(shape=self.shape, fraction=0.8)
        selected = 0
        for _ in range(20):
            mask.update()
            selected += int(mask()[h // 2, w // 2])
        self.assertGreater(selected, 0)

    def test_update_regenerates(self):
        mask = RadialMask(shape=self.shape, fraction=0.3)
        mask.update()
        m1 = mask().copy()
        mask.update()
        m2 = mask()
        self.assertFalse(np.array_equal(m1, m2))

    def test_inherits_exclude(self):
        h, w = self.shape
        exclude = np.zeros(self.shape, dtype=bool)
        exclude[h // 2, w // 2] = True
        mask = RadialMask(shape=self.shape, fraction=0.9, exclude=exclude)
        self.assertFalse(mask()[h // 2, w // 2])

    def test_any_pixels_selected(self):
        mask = RadialMask(shape=self.shape, fraction=0.3)
        self.assertTrue(mask().any())

    def rate(self, fraction, shape=(41, 61), draws=200):
        mask = RadialMask(shape=shape, fraction=fraction, seed=None)
        total = np.zeros(shape)
        for _ in range(draws):
            mask.update()
            total += mask()
        return total / draws

    def test_the_fraction_is_the_mean_of_the_selection(self):
        for fraction in (0., 0.1, 0.3, 0.5, 0.75, 0.9, 1.):
            with self.subTest(fraction=fraction):
                self.assertAlmostEqual(self.rate(fraction).mean(),
                                       fraction,
                                       delta=0.01)

    def test_the_selection_is_symmetric_about_the_center(self):
        for fraction in (0.3, 0.75):
            with self.subTest(fraction=fraction):
                rate = self.rate(fraction)
                corners = [rate[y, x].mean()
                           for y in (slice(8), slice(-8, None))
                           for x in (slice(8), slice(-8, None))]
                self.assertLess(np.ptp(corners), 0.05)
                self.assertGreater(min(corners), rate[18:23, 28:33].mean())


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
