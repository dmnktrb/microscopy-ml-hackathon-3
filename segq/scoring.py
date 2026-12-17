"""Small shared scoring helpers."""

import numpy as np

from .fibsem import CLASSES


def dice(a, b):
    """Macro Dice across foreground classes present in either mask."""
    n = len(CLASSES)
    counts = np.bincount((n * a + b).ravel(), minlength=n * n).reshape(n, n)
    sizes = (counts.sum(axis=0) + counts.sum(axis=1))[1:]
    valid = sizes > 0
    if not valid.any():
        return np.nan
    return float((2 * counts.diagonal()[1:][valid] / sizes[valid]).mean())


def ranks(scores):
    """Descending midranks (1 is best); tied scores share an average rank."""
    x = np.asarray(scores)
    if not np.isfinite(x).all():
        return np.full(len(x), (len(x) + 1) / 2)
    return 0.5 + (x[:, None] > x).sum(axis=0) + 0.5 * (x[:, None] == x).sum(axis=0)


def disagreement(masks):
    """Fraction of candidates outside the most common class at each pixel."""
    votes = np.maximum.reduce([(masks == c).sum(axis=0, dtype=np.uint8)
                               for c in range(len(CLASSES))])
    return 1 - votes.astype(np.float32) / len(masks)
