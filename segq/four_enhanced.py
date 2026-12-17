"""Enhanced FIB-SEM ranker: proofread forest plus non-proofread quality regressor.

The classifier is a five-seed Random Forest over all 158 anonymous features.
The ExtraTrees quality regressor trains only on the three non-proofread
candidates per training image, so it learns to order model predictions rather
than to memorise the proofread score.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier

from . import four_features, four_quality
from .fibsem import SLOTS
from .scoring import ranks

INPUTS = tuple(four_features.INPUTS + four_quality.INPUTS)
CLASSIFIER_SEEDS = (0, 1, 2, 3, 4)
CLASSIFIER_PARAMS = dict(n_estimators=500, max_features="sqrt", min_samples_leaf=2, n_jobs=1)
REGRESSOR_PARAMS = dict(n_estimators=800, max_features=.7, min_samples_leaf=2,
                        random_state=17, n_jobs=1)


def features(image, masks):
    """Return anonymous features (4, 158) and pairwise foreground mIoUs (4, 4)."""
    original = four_features.features(image, masks)
    peer, overlap = four_quality.features(image, masks)
    return np.column_stack((original, peer)), overlap


def combined_ranks(proofread_score, estimated_miou):
    """Reserve first place for the classifier; quality breaks ties and orders the rest."""
    p, q = np.asarray(proofread_score), np.asarray(estimated_miou)
    for values in (p, q):
        if values.shape != (4,) or not np.all((0 <= values) & (values <= 1)):
            raise ValueError("Expected four finite scores in [0, 1]")
    first = p == p.max()
    first &= q == q[first].max()
    # Equal scores after both comparisons share the same midrank.
    return ranks(np.where(first, 2., q))


@dataclass(frozen=True)
class Prediction:
    proofread_score: np.ndarray
    estimated_miou: np.ndarray
    rank: np.ndarray


def prediction_rows(case_id, prediction):
    for j, slot in enumerate(SLOTS):
        yield dict(case_id=case_id, candidate_id=slot,
                   proofread_score=prediction.proofread_score[j],
                   estimated_miou=prediction.estimated_miou[j], rank=prediction.rank[j])


def _validate(x):
    if (x.ndim != 3 or x.shape[1:] != (4, len(INPUTS))
            or not len(x) or not np.isfinite(x).all()):
        raise ValueError("Expected a finite feature matrix for each quartet")


@dataclass
class EnhancedRanker:
    classifiers: tuple
    regressor: ExtraTreesRegressor
    columns: tuple = INPUTS

    def predict_features(self, x):
        """Return one prediction per quartet in input order."""
        _validate(x)
        if self.columns != INPUTS:
            raise ValueError("The saved model uses a different feature layout")
        flat = x.reshape(-1, len(INPUTS))
        proofread = sum(c.predict_proba(flat)[:, 1]
                        for c in self.classifiers) / len(self.classifiers)
        quality = np.clip(self.regressor.predict(flat), 0, 1)
        return [Prediction(p, q, combined_ranks(p, q))
                for p, q in zip(proofread.reshape(-1, 4), quality.reshape(-1, 4))]

    def predict(self, image, masks):
        """Rank a new image and four anonymous masks without an answer key."""
        x, _ = features(image, masks)
        return self.predict_features(x[None])[0]


def _ordered(flat, labels):
    order = np.lexsort(np.column_stack((flat, labels)).T)
    return flat[order], labels[order]


def fit(x, flags, overlaps):
    """Fit on training quartets only. flags has one proofread per quartet."""
    x = np.asarray(x)
    flags = np.asarray(flags)
    overlaps = np.asarray(overlaps)
    _validate(x)
    if (flags.shape != (len(x), 4) or not np.isin(flags, (0, 1)).all()
            or not (flags.sum(axis=1) == 1).all()):
        raise ValueError("Expected one proofread flag per training image")
    if (overlaps.shape != (len(x), 4, 4) or not np.all((0 <= overlaps) & (overlaps <= 1))
            or not np.array_equal(overlaps, overlaps.transpose(0, 2, 1))
            or not (overlaps.diagonal(axis1=1, axis2=2) == 1).all()):
        raise ValueError("Expected symmetric pairwise mIoUs with a unit diagonal")

    flat = x.reshape(-1, len(INPUTS))
    labels = flags.astype(int).ravel()
    xo, yo = _ordered(flat, labels)
    classifiers = []
    for seed in CLASSIFIER_SEEDS:
        clf = RandomForestClassifier(**{**CLASSIFIER_PARAMS, "random_state": seed})
        classifiers.append(clf.fit(xo, yo))

    target = overlaps[flags.astype(bool)].ravel()
    nonproof = ~flags.astype(bool)
    reg_x = x[nonproof]
    reg_y = target[nonproof.ravel()]
    reg_x, reg_y = _ordered(reg_x, reg_y)
    regressor = ExtraTreesRegressor(**REGRESSOR_PARAMS).fit(reg_x, reg_y)
    return EnhancedRanker(tuple(classifiers), regressor)
