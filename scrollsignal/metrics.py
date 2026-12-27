"""Rank statistics, including average ranks for ties."""

import numpy as np
from scipy.stats import rankdata


def auc(labels, values):
    y = np.asarray(labels)
    v = np.asarray(values)
    if y.shape != v.shape or not np.isfinite(v).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite scores and aligned binary labels")
    n = int(y.sum())
    if not 0 < n < y.size:
        raise ValueError("Both label classes are required")
    # scipy may preserve float32 inputs. Rank sums scale as the square of n.
    pos = rankdata(v.astype(np.float64, copy=False).ravel())[y.ravel() > 0].sum(dtype=np.float64)
    return float((pos - n * (n + 1) / 2) / (n * (y.size - n)))
