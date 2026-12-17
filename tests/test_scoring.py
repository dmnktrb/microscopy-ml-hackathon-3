import unittest

import numpy as np

from segq.scoring import dice, disagreement, ranks


class ScoringTests(unittest.TestCase):
    def test_foreground_macro_dice(self):
        a = np.array([0, 1, 1, 0], np.uint8)
        b = np.array([0, 1, 1, 2], np.uint8)
        self.assertEqual(dice(a, b), 0.5)
        self.assertEqual(dice(a, a), 1)
        self.assertTrue(np.isnan(dice(a * 0, a * 0)))

    def test_midranks_and_full_fallback(self):
        np.testing.assert_array_equal(ranks([4, 3, 4, -2]), [1.5, 3, 1.5, 4])
        np.testing.assert_array_equal(ranks([1, np.nan, 2]), [2, 2, 2])

    def test_disagreement(self):
        truth = np.zeros((20, 20), dtype=np.uint8)
        truth[6:11, 6:11] = 1
        shifted = np.roll(truth, 2, axis=1)
        masks = np.stack([truth, shifted, shifted, shifted])
        np.testing.assert_allclose(disagreement(masks), (truth != shifted) / 4)
