import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor as RealExtraTreesRegressor

if any(find_spec(pkg) is None for pkg in ("cv2", "sklearn")):
    raise unittest.SkipTest("Install requirements.txt for combined ranking")

from segq import four_enhanced as model


class EnhancedTests(unittest.TestCase):
    @patch.dict(model.CLASSIFIER_PARAMS, n_estimators=8)
    @patch.dict(model.REGRESSOR_PARAMS, n_estimators=8)
    def test_fit_uses_nonproofread_rows_and_is_permutation_invariant(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(3, 4, 158))
        flags = np.eye(4, dtype=int)[[0, 2, 1]]
        overlaps = rng.uniform(.5, 1, size=(3, 4, 4))
        overlaps = (overlaps + overlaps.transpose(0, 2, 1)) / 2
        overlaps[:, np.arange(4), np.arange(4)] = 1
        captured = {}

        class SpyRegressor(RealExtraTreesRegressor):
            def fit(self, features, target):
                captured["x"] = features.copy()
                captured["y"] = target.copy()
                return super().fit(features, target)

        with patch.object(model, "ExtraTreesRegressor", SpyRegressor):
            fitted = model.fit(x, flags, overlaps)
        self.assertEqual(len(fitted.classifiers), len(model.CLASSIFIER_SEEDS))
        self.assertEqual(len(fitted.regressor.estimators_), 8)
        self.assertEqual(fitted.regressor.n_features_in_, 158)
        # Three training quartets give 12 rows; only the 9 non-proofread rows train quality.
        self.assertEqual(captured["x"].shape, (9, 158))
        proofread_rows = overlaps[flags.astype(bool)].ravel()
        expected = proofread_rows[~flags.astype(bool).ravel()]
        np.testing.assert_array_equal(captured["y"], np.sort(expected))
        initial = fitted.predict_features(x[:1])[0]
        order = [2, 0, 3, 1]
        permuted = fitted.predict_features(x[:1, order])[0]
        for field in ("rank", "proofread_score", "estimated_miou"):
            np.testing.assert_allclose(getattr(initial, field)[order], getattr(permuted, field))
        self.assertEqual(fitted.classifiers[0].n_features_in_, 158)

    def test_bad_inputs_rejected(self):
        x = np.zeros((1, 4, 158))
        valid = np.array([[1, 0, 0, 0]])
        with self.assertRaises(ValueError):
            model.fit(x, valid * 0, np.eye(4)[None])
        with self.assertRaises(ValueError):
            model.fit(x, valid, np.ones((1, 4, 4))[None][0] * .5)
        with self.assertRaises(ValueError):
            model.fit(x, valid, np.triu(np.ones((4, 4)))[None])
