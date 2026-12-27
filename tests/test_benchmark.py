from hashlib import sha256
from unittest.mock import Mock

import numpy as np
import pytest
from evaluation import benchmark as bm


def record(data):
    return {
        "key": "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/132/43/21",
        "sha256": sha256(data).hexdigest(),
    }


def test_only_exact_source_chunks_accepted(tmp_path, monkeypatch):
    raw = bytes(128**3)
    row = record(raw)
    with pytest.raises(FileNotFoundError):
        bm.chunk(tmp_path, row, False)
    fake = Mock(return_value=b"a")
    monkeypatch.setattr(bm, "read_object", fake)
    with pytest.raises(ValueError):
        bm.chunk(tmp_path, row, True)
    assert not (tmp_path / row["sha256"]).exists()
    fake.return_value = raw
    first = bm.chunk(tmp_path, row, True)
    assert first.shape == (128,) * 3 and first.dtype == np.uint8
    assert np.array_equal(first, bm.chunk(tmp_path, row, False))
    assert fake.call_count == 2
    path = tmp_path / row["sha256"]
    # Right length, wrong content. Size alone cannot establish chunk identity.
    path.write_bytes(b"x" + raw[1:])
    with pytest.raises(ValueError, match="verification"):
        bm.chunk(tmp_path, row, True)
    assert fake.call_count == 2
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        bm.chunk(tmp_path, row, False)
    for patch in (
        {"key": "../x"},
        {"sha256": "../y"},
        {"key": "file:///something"},
        {"key": "other/key"},
    ):
        with pytest.raises(ValueError):
            bm.chunk(tmp_path, {**row, **patch}, True)
    assert fake.call_count == 2


def test_labels_are_only_used_after_prediction(monkeypatch):
    pred = []

    def model(ct, delta, reader, *, bend):
        assert ct.shape == (128,) * 3 and tuple(delta) == (0, 1, 0) and reader == "frozen"
        pred.append(bend)
        return np.full(ct.shape, bend, "f"), np.ones(ct.shape, "f")

    monkeypatch.setattr(bm, "score_cube", model)
    q = np.array(
        [
            [63.5, 63.5, 63.5, 0.0, 1.0, 0.0, 11.0, 12.0, 1.0],
            [64.5, 62.5, 63.5, 0.0, 1.0, 0.0, 14.0, 15.0, 0.0],
            [2.0, 63.5, 63.5, 0.0, 1.0, 0.0, 12.0, 19.0, 0.0],
        ],
        dtype="f",
    )
    out = bm.measure(np.zeros((128,) * 3, "u1"), np.array([0, 1, 0]), "frozen", q, 7, 0.5)
    assert out.shape == (2, 55) and list(out[:, 0]) == [1, 0]
    assert pred == [0.0, 0.65] and np.all(out[:, 1] == 7)
    assert np.allclose(out[:, 5:30], 0.0) and np.allclose(out[:, 30:], 0.65)
    assert np.array_equal(out[:, 3:5], q[:2, 6:8])


def test_consistency_guard_on_invalid_weights(monkeypatch):
    z = np.zeros((128,) * 3, "f")
    monkeypatch.setattr(bm, "score_cube", lambda *a, **kw: (z, z))
    q = np.array([[63.5, 63.5, 63.5, 0.0, 1.0, 0.0, 11.0, 12.0, 1.0]], "f")
    with pytest.raises(ValueError, match="support"):
        bm.measure(np.zeros((128,) * 3, "u1"), [0, 1, 0], "frozen", q, 3, 0.0)
