import unittest
import numpy as np

from pylorenzmie.analysis import Hologram, Mask, RadialMask


class TestMask(unittest.TestCase):

    def setUp(self):
        self.shape = (128, 128)
        self.mask = Mask(shape=self.shape)

    def test_fraction(self, value=0.2):
        self.mask.fraction = value
        self.assertEqual(self.mask.fraction, value)
        fraction = np.sum(self.mask()) / self.mask().size
        self.assertAlmostEqual(value, fraction, 1, 'within tolerances')

    def test_fraction_unity(self):
        self.test_fraction(1.)

    def test_exclude(self):
        exclude = np.zeros(self.shape, dtype=bool)
        self.mask.exclude = exclude
        self.assertEqual(exclude.size, self.mask().size)

    def test_shape_sets_mask(self):
        self.assertEqual(self.mask().shape, self.shape)

    def test_update_regenerates_mask(self):
        m1 = self.mask().copy()
        self.mask.update()
        m2 = self.mask()
        # Two independent draws are unlikely to be identical
        self.assertFalse(np.array_equal(m1, m2))

    def test_exclude_suppresses_pixels(self):
        exclude = np.ones(self.shape, dtype=bool)
        self.mask.fraction = 1.
        self.mask.exclude = exclude
        self.assertEqual(np.sum(self.mask()), 0)

    def test_properties(self):
        self.assertIn('fraction', self.mask.properties)
        self.assertEqual(self.mask.properties['fraction'], self.mask.fraction)

    def test_json_roundtrip(self):
        self.mask.fraction = 0.3
        s = self.mask.to_json()
        self.mask.fraction = 0.1
        self.mask.from_json(s)
        self.assertAlmostEqual(self.mask.fraction, 0.3)

    # --- determinism ---

    def test_exact_pixel_count(self):
        self.mask.fraction = 0.1
        expected = round(0.1 * self.shape[0] * self.shape[1])
        for _ in range(5):
            self.mask.update()
            self.assertEqual(int(self.mask().sum()), expected)

    def test_exact_count_with_exclusions(self):
        exclude = np.zeros(self.shape, dtype=bool)
        exclude[:, :64] = True
        mask = Mask(shape=self.shape, fraction=0.25, exclude=exclude)
        self.assertEqual(int(mask().sum()), round(0.25 * 64 * 128))
        self.assertFalse(np.any(mask()[exclude]))

    def test_seed_makes_the_mask_reproducible(self):
        a = Mask(shape=self.shape, fraction=0.2, seed=7)
        b = Mask(shape=self.shape, fraction=0.2, seed=7)
        np.testing.assert_array_equal(a(), b())
        first = a().copy()
        a.update()                      # redrawn, but from the same seed
        np.testing.assert_array_equal(a(), first)

    def test_different_seeds_differ(self):
        a = Mask(shape=self.shape, fraction=0.2, seed=1)
        b = Mask(shape=self.shape, fraction=0.2, seed=2)
        self.assertFalse(np.array_equal(a(), b()))

    def test_seed_applies_to_apply(self):
        hologram = Hologram(np.random.rand(*self.shape))
        self.mask.seed = 3
        d1, c1 = self.mask.apply(hologram)
        d2, c2 = self.mask.apply(hologram)
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(c1, c2)

    def test_unseeded_draws_differ(self):
        a = Mask(shape=self.shape, fraction=0.2)
        b = Mask(shape=self.shape, fraction=0.2)
        self.assertFalse(np.array_equal(a(), b()))

    def test_global_random_state_is_neither_used_nor_disturbed(self):
        np.random.seed(0)
        before = np.random.get_state()[1].copy()
        Mask(shape=self.shape, fraction=0.2)
        Mask(shape=self.shape, fraction=0.2, seed=5)
        np.testing.assert_array_equal(np.random.get_state()[1], before)
        # and the global seed does not control the mask
        np.random.seed(0)
        a = Mask(shape=self.shape, fraction=0.2)
        np.random.seed(0)
        b = Mask(shape=self.shape, fraction=0.2)
        self.assertFalse(np.array_equal(a(), b()))

    # --- apply ---

    def test_apply_returns_tuple(self):
        '''apply returns a (data, coordinates) tuple.'''
        hologram = Hologram(np.random.rand(*self.shape))
        result = self.mask.apply(hologram)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_apply_data_shape(self):
        '''apply data has shape (nselected,).'''
        hologram = Hologram(np.random.rand(*self.shape))
        data, coords = self.mask.apply(hologram)
        self.assertEqual(data.ndim, 1)
        self.assertEqual(data.shape[0], coords.shape[1])

    def test_apply_coords_shape(self):
        '''apply coordinates have shape (2, nselected).'''
        hologram = Hologram(np.random.rand(*self.shape))
        data, coords = self.mask.apply(hologram)
        self.assertEqual(coords.shape[0], 2)

    def test_apply_sets_shape(self):
        '''apply updates mask shape to match hologram.'''
        new_shape = (64, 80)
        hologram = Hologram(np.random.rand(*new_shape))
        self.mask.apply(hologram)
        self.assertEqual(self.mask.shape, new_shape)

    def test_apply_selects_correct_pixels(self):
        '''apply data matches manual boolean indexing.'''
        hologram = Hologram(np.random.rand(*self.shape))
        data, coords = self.mask.apply(hologram)
        m = self.mask()
        np.testing.assert_array_equal(data, hologram.data[m])
        np.testing.assert_array_equal(coords, hologram.coordinates[:, m])

    def test_apply_respects_exclude(self):
        '''apply does not return pixels marked in exclude.'''
        hologram = Hologram(np.random.rand(*self.shape))
        exclude = np.zeros(self.shape, dtype=bool)
        exclude[0, :] = True  # exclude entire top row (y == 0)
        self.mask.fraction = 1.
        self.mask.exclude = exclude
        _, coords = self.mask.apply(hologram)
        self.assertFalse(np.any(coords[1] == 0.))

    def test_exclude_before_shape_change_does_not_raise(self):
        '''Setting exclude for a new shape before apply() does not crash.

        Regression: FitWidget sets mask.exclude from the incoming crop
        before optimizer.optimize() calls mask.apply(), which updates
        mask.shape.  If the crop size changed between calls the old
        mask shape and the new exclude shape disagreed, causing an
        IndexError in update().
        '''
        new_shape = (self.shape[0] + 1, self.shape[1])
        exclude = np.zeros(new_shape, dtype=bool)
        exclude[0, :] = True
        self.mask.exclude = exclude   # shape mismatch — must not raise
        hologram = Hologram(np.random.rand(*new_shape))
        self.mask.fraction = 1.
        data, coords = self.mask.apply(hologram)
        self.assertFalse(np.any(coords[1] == 0.))

    def test_an_exclude_of_another_shape_is_refused(self):
        hologram = Hologram(np.ones(self.shape))
        self.mask.exclude = np.ones((self.shape[0], self.shape[1] + 1),
                                    dtype=bool)
        with self.assertRaisesRegex(ValueError, 'shape'):
            self.mask.apply(hologram)

    def test_masks_with_excluded_pixels_can_be_compared(self):
        def mask(cls=Mask, exclude=None, **kwargs):
            return cls(shape=(4, 5), exclude=exclude, **kwargs)

        some = np.zeros((4, 5), dtype=bool)
        other = some.copy()
        other[1, 2] = True
        self.assertEqual(mask(exclude=some), mask(exclude=some.copy()))
        self.assertEqual(mask(), mask())
        self.assertNotEqual(mask(exclude=some), mask(exclude=other))
        self.assertNotEqual(mask(exclude=some), mask())
        self.assertNotEqual(mask(fraction=0.2), mask())
        self.assertNotEqual(mask(seed=1), mask())
        self.assertNotEqual(mask(RadialMask), mask())


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
