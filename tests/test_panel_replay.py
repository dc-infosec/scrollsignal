"""Geometry stays outside crop prediction in the optional display replay."""

import json
from hashlib import sha256

import numpy as np
import pytest
from evaluation import panel_replay as replay


def test_eight_way_overlap_and_normal_sampling():
    points = np.array([[[112.0, 96.0, 80.0], [226.0, 106.0, 100.0]]])
    normals = np.array([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]])
    calls = []

    def patch(origin):
        calls.append(origin)
        # Do not allocate a full 128³ store in this test.
        v = np.arange(128, dtype="f")[:, None, None] + origin[0]
        return np.broadcast_to(v / 400.0, (128,) * 3), np.broadcast_to(np.float32(1.0), (128,) * 3)

    result = replay.sample(points, normals, patch)
    assert len(calls) == 16 and len(set(calls)) == 16
    np.testing.assert_allclose(result, points[..., 0] / 400.0, rtol=1.0e-6)
    with pytest.raises(ValueError, match="support"):
        replay.sample(points, normals, lambda o: (np.zeros((128,) * 3, "f"),) * 2)


def test_half_step_crops_contain_correct_octants(tmp_path):
    pieces = []
    for z in (0, 1):
        for y in (0, 1):
            for x in (0, 1):
                raw = bytes([z * 4 + y * 2 + x]) * 128**3
                key = f"PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/{z}/{y}/{x}"
                tag = sha256(raw).hexdigest()
                (tmp_path / tag).write_bytes(raw)
                pieces.append({"key": key, "sha256": tag})
    read = replay.crops(pieces, tmp_path, False)
    data = read((64, 64, 64))
    assert data.shape == (128,) * 3
    assert data[::64, ::64, ::64].ravel().tolist() == list(range(8))


def test_replay_cli_uses_checked_display_positions(tmp_path, monkeypatch):
    z = np.zeros((1, 1, 3))
    z[0, 0, :] = 100.0
    target = tmp_path / "panel-2.npz"
    np.savez(target, points=z, normals=np.array([[[0.0, 1.0, 0.0]]]), v3_curved=np.array([[0.25]]))
    table = tmp_path / "panels.json"
    table.write_text(
        json.dumps({"2": {"sha256": sha256(target.read_bytes()).hexdigest(), "chunks": []}})
    )
    monkeypatch.setattr(replay, "TABLE", table)
    monkeypatch.setattr(replay, "open_reader", lambda *a: 123)
    monkeypatch.setattr(replay, "crops", lambda *a: lambda origin: np.zeros((128,) * 3, dtype="u1"))
    monkeypatch.setattr(replay, "direction", lambda *a: lambda origin: np.array([0.0, 1.0, 0.0]))
    sentinel = []

    def model(ct, toward, reader, bend):
        sentinel.append((reader, bend))
        assert ct.shape == (128,) * 3
        return np.full((128,) * 3, 0.25, dtype="f"), np.ones((128,) * 3, "f")

    monkeypatch.setattr(replay, "score_cube", model)
    out = tmp_path / "out.npy"
    args = [
        "2",
        "v3",
        "curved",
        "--device",
        "cpu",
        "--cache",
        str(tmp_path),
        "--references",
        str(tmp_path),
        "--out",
        str(out),
    ]
    assert replay.main(args) == 0
    assert sentinel == [(123, 0.65)] * 8
    np.testing.assert_equal(np.load(out), np.array([[0.25]]))
    with pytest.raises(FileExistsError):
        replay.main(args)
