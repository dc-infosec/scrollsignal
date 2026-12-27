import numpy as np
import pytest
import torch
from scrollsignal.reader import Reader, robust


def test_normalize_has_no_information_across_patches():
    a = np.arange(17 * 32 * 32).reshape(17, 32, 32).astype(np.float32)
    input_x = np.stack((a, 2 * a + 3, a * 0 + 33, a[::-1]))
    values = robust(input_x)
    assert values.shape == input_x.shape
    np.testing.assert_allclose(values[0], values[1], atol=1e-6)
    np.testing.assert_array_equal(values[0][::-1], values[-1])
    assert np.max(np.abs(values[2])) == 0
    assert np.median(abs(values[0])) == pytest.approx(1 / 1.4826)
    assert np.isfinite(values).all()


def test_outliers_and_low_contrast():
    a = np.full((2, 17, 32, 32), 23, np.float32)
    a[0, 1, 1, 1:9] = 73
    a[1, 5] = 24
    y = robust(a)
    assert not y[0].any()
    assert 3 < y[1].max() < 5
    with pytest.raises(ValueError):
        robust(a[:, :16])
    a[1, 3, 5, 0] = np.nan
    with pytest.raises(ValueError):
        robust(a)


def test_model_rejects_unknown_state_and_tensor_types():
    with pytest.raises((TypeError, ValueError)):
        Reader({})
    with pytest.raises((TypeError, ValueError)):
        Reader({"depth_fusion.features.0.weight": torch.zeros(16, 1, 3, 3, 3, dtype=torch.int64)})
