"""Compare two frozen predictors on the same raw CT cubes.

This is a block resampling sensitivity check. Nearby cubes can be correlated.
The intervals are descriptive, with no claim of independence or legibility.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scrollsignal.metrics import auc

CASES = ("w041", "w044", "2", "3", "4", "0")


def wins(labels, index, score):
    """Entry i,j counts concordant positive(i)/negative(j) pairs. Ties count half."""
    pos = labels == 1
    positive = score[pos]
    pos_id = index[pos]
    negative = score[~pos]
    neg_id = index[~pos]
    k = int(index.max()) + 1
    matrix = np.zeros((k, k), np.float64)
    for j in range(k):
        values = np.sort(negative[neg_id == j])
        if not values.size:
            continue
        ranks = (
            values.searchsorted(positive, side="left") + values.searchsorted(positive, side="right")
        ) * 0.5
        matrix[:, j] = np.bincount(pos_id, ranks, minlength=k)
    return matrix


def trial_auc(matrix, pos, neg, counts):
    """Compute pooled AUC exactly for each block multiplicity vector."""
    numer = ((counts @ matrix) * counts).sum(1)
    denom = (counts @ pos) * (counts @ neg)
    return np.divide(numer, denom, out=np.full_like(numer, np.nan, dtype=float), where=denom > 0)


def paired(y, group, scores, draws=5000, seed=27):
    if y.ndim != 1 or scores.shape != (len(y), 2) or group.shape != y.shape or draws < 1:
        raise ValueError("Expected aligned binary labels, groups and two scores")
    estimates = np.array([auc(y, scores[:, i]) for i in range(2)])
    groups, idx = np.unique(group, return_inverse=True)
    k = len(groups)
    if k < 2 or not np.isfinite(group).all():
        raise ValueError("Need at least two defined blocks")
    pos = np.bincount(idx[y == 1], minlength=k)
    neg = np.bincount(idx[y == 0], minlength=k)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(k, np.full(k, 1 / k), size=draws).astype(np.float64)
    values = []
    for j, score in enumerate(scores.T):
        matrix = wins(y, idx, score)
        whole = matrix.sum() / (pos.sum() * neg.sum())
        if abs(whole - estimates[j]) > 1.0e-10:
            raise ArithmeticError("pair matrix and rank AUC disagree")
        values.append(trial_auc(matrix, pos, neg, counts))
    changes = values[1] - values[0]
    valid = changes[np.isfinite(changes)]
    if not len(valid):
        raise ValueError("Every resample lacked a class")
    return {
        "straight": float(estimates[0]),
        "curved": float(estimates[1]),
        "difference": float(estimates[1] - estimates[0]),
        "interval": np.quantile(valid, [0.025, 0.975]).tolist(),
        "blocks": k,
        "draws": len(valid),
        "attempts": draws,
        "seed": seed,
    }


def summarize(rows, draws=5000):
    if rows.ndim != 2 or rows.shape[1] != 55 or not np.isfinite(rows).all():
        raise ValueError("Expected 55 finite columns")
    y, group = rows[:, :2].T
    pred = (rows[:, 5:30], rows[:, 30:55])
    slab = np.column_stack([v[:, 9:16].mean(1) for v in pred])
    result = paired(y, group, slab, draws)
    within = []
    for g in np.unique(group):
        test = group == g
        if min(int(y[test].sum()), int((1 - y[test]).sum())) >= 80:
            within.append([auc(y[test], v[test]) for v in slab.T])
    profiles = [x[y == 1].mean(0, dtype=np.float64) - x[y == 0].mean(0, dtype=np.float64) for x in pred]
    result.update(
        n=len(y),
        positive=int(y.sum()),
        center=[auc(y, v[:, 12]) for v in pred],
        median=np.median(within, axis=0).tolist() if within else None,
        local_mean=np.mean(within, axis=0).tolist() if within else None,
        local_count=len(within),
        direction_mismatch=float(np.mean(rows[:, 2] < 0)),
        contrast=[v.tolist() for v in profiles],
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = {}
    for case in CASES:
        report = summarize(np.load(args.folder / (case + ".npy"), allow_pickle=False))
        print(
            case,
            report["n"],
            report["draws"],
            "paired Δ, block percentiles",
            np.round([report["difference"], *report["interval"]], 5),
            flush=True,
        )
        results[case] = report
    with args.output.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
