import numpy as np
import torch
from scrollsignal.bend import gather, integrate, monotone, torch_robust, trace
from scrollsignal.frame import Frame
from scrollsignal.reader import robust


def test_dct_height_recovers_an_oblique_plane():
    r, c = np.indices((27, 33), dtype=np.float32)
    dy = np.full_like(r, 1.25)
    dx = np.full_like(r, -0.5)
    result = integrate(dy, dx, penalty=0.0)
    np.testing.assert_allclose(result, 1.25 * (r - r.mean()) - 0.5 * (c - c.mean()), atol=8.0e-5)
    np.testing.assert_allclose(integrate(dy * 0.0, dx * 0.0), 0, atol=1.0e-6)


def test_curved_ribbons_stay_ordered_and_follow_visible_layers():
    d, v, u = np.indices((96,) * 3, dtype=np.float32)
    height = 4 * np.sin(v / 96 * np.pi * 2) + 0.05 * (u - 47.5)
    a = 100 + 40 * np.cos((d - height) / 12 * 2 * np.pi)
    D = np.arange(8, 88, 4)
    h = trace(a, D)
    assert h.shape == (len(D), 96, 96)
    assert np.all(np.diff(h, axis=0) > 0.5)
    assert np.mean(np.abs(h[4:-4, 8:-8, 8:-8] - D[4:-4, None, None] - height[0, 8:-8, 8:-8])) < 1.25


def test_order_is_strict_even_near_folds():
    a = np.random.default_rng(33).normal(0, 9, (11, 7, 9)).astype(np.float32)
    d = np.arange(11, dtype=np.float32) * 3
    raw = d[:, None, None] + a
    h = monotone(raw, d)
    assert np.all(np.diff(h, axis=0) > 0.45)
    assert np.max(np.abs(h - d[:, None, None])) <= np.max(abs(a)) + 1e-4


def test_sampling_matches_axis_aligned_reader_and_transverse_flip():
    d, v, u = np.indices((64,) * 3, dtype=np.float32)
    ct = d + 2 * v + 3 * u
    frame = Frame.estimate(v, (0, 1, 0))
    heights = np.broadcast_to(np.array([14, 34])[:, None, None], (2, 64, 64)).copy()
    a = gather(torch.tensor(ct), frame, torch.tensor(heights, dtype=torch.float32), tilt=True)
    assert a.shape == (2, 17, 64, 64)
    np.testing.assert_allclose(
        a.numpy(), np.stack((ct[:, 6:23], ct[:, 26:43])).transpose(0, 2, 1, 3), atol=0.0001
    )


def test_robust_on_device_agrees_with_reference_including_singularities():
    a = np.random.default_rng(88).integers(0, 255, (5, 17, 64, 64)).astype(np.float32)
    a[0] = 14
    a[1] = 0
    a[1, 0] = 2
    a[2] = 0
    a[2, :, 9, 9] = 32
    out = torch_robust(torch.from_numpy(a))
    np.testing.assert_allclose(out.numpy(), robust(a), atol=0.0001, rtol=0.0001)
