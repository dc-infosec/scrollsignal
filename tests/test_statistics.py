import numpy as np
import pytest
from evaluation.statistics import paired, summarize, trial_auc, wins
from scrollsignal.metrics import auc


def test_paired_auc_preserves_multiplicity_and_ties():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1])
    group = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    scores = np.array([0, 1, 0, 1, 0, 0, 1, 0, 0])
    mat = wins(y, group, scores)
    assert mat.shape == (3, 3)
    weight = np.array([[1, 1, 1], [2, 1, 0], [0, 2, 1], [0, 0, 3]])
    n = np.bincount(group[y == 0])
    p = np.bincount(group[y == 1])
    values = trial_auc(mat, p, n, weight)
    for counts, number in zip(weight, values, strict=True):
        take = np.repeat(np.arange(len(y)), counts[group])
        assert auc(y[take], scores[take]) == pytest.approx(number)


def test_large_float32_rank_sum_exact_with_many_ties():
    y = np.tile(np.array([0, 0, 1], np.int32), 35003)
    x = np.tile(np.array([0, 1, 1], np.float32), 35003)
    assert abs(auc(y, x) - 0.75) < 1.0e-13


def test_paired_changes_have_opposite_signs():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    group = np.repeat([10, 11, 19, 7], 2)
    arr = np.column_stack([1 - y, y])
    out = paired(y, group, arr, draws=400)
    assert out["difference"] == 1 and out["blocks"] == 4
    assert out["draws"] == 400
    assert np.allclose(out["interval"], [1.0, 1.0])
    rev = paired(y, group, arr[:, ::-1], draws=400)
    assert rev["difference"] == -1 and np.allclose(rev["interval"], [-1.0, -1.0])


def test_unsupported_draws_excluded_and_counted():
    out = paired(
        np.array([1, 1, 0, 0]),
        np.array([1, 1, 4, 4]),
        np.array([[1, 0], [1, 0], [0, 1], [0, 1]]),
        draws=300,
    )
    assert 0 < out["draws"] < 300
    assert out["attempts"] == 300 and out["difference"] == -1


def test_summary_marks_unusable_data():
    with pytest.raises(ValueError):
        paired(np.ones(2), np.arange(2), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        paired(np.array([0, 1]), np.zeros(2), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        summarize(np.ones((2, 54)))
