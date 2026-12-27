import numpy as np
import pytest
import torch
from scrollsignal.frame import Frame
from scrollsignal.volume import local_score, score_cube, to_depth, to_world


class Proxy:
    device = torch.device("cpu")

    def logits(self, x):
        return x[:, 8]


def test_nonuniform_inverse_interpolates_in_physical_units():
    h = torch.tensor([1.0, 3.0, 4.0, 6.0])[:, None, None].expand(-1, 8, 8)
    a = to_depth(h, 2 * h + 3)
    assert a.shape == (8, 8, 8)
    torch.testing.assert_close(a[:, 0, 0], torch.tensor([5.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 15.0]))
    h = h.clone()
    h[:, 4:] += 0.25
    a = to_depth(h, h.clone())
    torch.testing.assert_close(a[3], torch.full((8, 8), 3.0))


def test_local_score_is_monotone_and_peaks_at_the_input_slab():
    raw = torch.full((64, 64, 64), -0.8)
    raw[28:33] = 1.0
    p = local_score(raw)
    assert p[:, 21, 22].argmax() == 30 and p[30, 2, 2] > 0.98
    assert p.min() >= 0.0 and p.max() <= 1.0
    assert p[22, 21, 22] < p[3, 21, 22]
    assert p.shape == raw.shape
    assert torch.isfinite(p).all()


def test_transform_back_retains_axis_order_and_zero_support_outside():
    z, y, x = np.indices((64,) * 3, dtype=np.float32)
    frame = Frame.estimate(y, [0, 1, 0])
    raw = torch.from_numpy((x + 2 * y + 4 * z) / 500)
    v, w = to_world(raw, frame)
    np.testing.assert_allclose(v, (x + 2 * z + 4 * y) / 500, atol=0.0001)
    assert w.max() == pytest.approx(1) and w.min() == 0.0
    assert np.min(w[16:-16, 16:-16, 16:-16]) > 0


def test_cube_infers_dense_scores_with_only_an_umbilicus_direction():
    z, y, _x = np.indices((64,) * 3, dtype=np.float32)
    ct = (100 + 50 * np.cos((y - z * 0.05) * 0.5)).astype(np.uint8)
    p, w = score_cube(ct, [0, 1, 0], Proxy(), batch=6)
    assert p.shape == w.shape == ct.shape
    assert p.min() >= 0.0 and p.max() <= 1.0
    assert np.std(p[20:44, 20:44, 20:44]) > 0.15
    assert w[18:-18, 18:-18, 18:-18].min() > 0.0
    a, b = score_cube(ct, [0, 1, 0], Proxy(), batch=2)
    np.testing.assert_allclose(p, a, atol=1e-5)
    np.testing.assert_array_equal(w, b)
    flat, weight = score_cube(ct * 0, [0, 1, 0], Proxy())
    assert not flat.any()
    assert np.isfinite(weight).all()
    with pytest.raises(ValueError):
        score_cube(ct, [0, 1, 0], Proxy(), step=0)
    with pytest.raises(ValueError):
        score_cube(ct[:32], [0, 1, 0], Proxy())
    with pytest.raises(ValueError):
        score_cube(ct, [0, np.nan, 0], Proxy())
