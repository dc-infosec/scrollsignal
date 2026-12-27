"""Synthetic, offline CLI runs through scoring, I/O and the paired bootstrap."""

import json
from hashlib import sha256
from unittest.mock import Mock

import numpy as np
import pytest
from evaluation import benchmark as bm


@pytest.mark.parametrize(("study", "scroll"), [("transfer", "PHerc0841"), ("curvature", "PHerc0500P2")])
def test_offline_ablation_end_to_end(tmp_path, monkeypatch, study, scroll):
    line = json.dumps(
        {"control_points": [{"x": 63.5, "y": 128.0, "z": z} for z in (0.0, 800.0)]}
    ).encode()
    (tmp_path / f"{scroll}.json").write_bytes(line)
    monkeypatch.setattr(bm, "centres", lambda: {scroll: {"sha256": sha256(line).hexdigest()}})
    chunks = []
    for i in (0, 1):
        data = bytes([i]) * 128**3
        digest = sha256(data).hexdigest()
        (tmp_path / digest).write_bytes(data)
        key = f"{scroll}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/{i}/0/0"
        chunks.append({"key": key, "sha256": digest})
    refs = np.array(
        [[63.5, 63.5, x, 0.0, 1.0, 0.0, 18.0, 15.0, float(x > 64)] for x in [53.0, 74.0]] * 2, "f"
    )
    reference = tmp_path / "test.npz"
    np.savez(reference, refs=refs, ends=[0, 2, 4])
    catalogue = tmp_path / "cases.json"
    item = {
        "scroll": scroll,
        "study": study,
        "offset": 0.5,
        "chunks": chunks,
        "sha256": sha256(reference.read_bytes()).hexdigest(),
    }
    catalogue.write_text(json.dumps({"test": item}))
    monkeypatch.setattr(bm, "CATALOGUE", catalogue)
    model = object()
    loader = Mock(return_value=model)
    monkeypatch.setattr(bm, "open_reader" if study == "transfer" else "load_pinned", loader)
    seen = []

    def predict(ct, direction, reader, *, bend):
        seen.append((int(ct[0, 0, 0]), bend))
        assert reader is model
        assert np.allclose(direction, [0, 64.5 if scroll == "PHerc0841" else 1.0, 0])
        ramp = np.arange(128, dtype="f") / 127.0
        return np.broadcast_to(ramp if bend else 1.0 - ramp, ct.shape), np.ones(ct.shape, "f")

    monkeypatch.setattr(bm, "score_cube", predict)
    out = tmp_path / "measured"
    args = [
        "test",
        "--cache",
        str(tmp_path),
        "--references",
        str(tmp_path),
        "--assets",
        str(tmp_path),
        "--out",
        str(out),
        "--device",
        "cpu",
    ]
    assert bm.main(args) == 0
    assert seen == [(0, 0.0), (0, 0.65), (1, 0.0), (1, 0.65)]
    assert loader.call_count == 1
    metrics = json.loads((out / "metrics.json").read_text())
    assert (metrics["n"], metrics["blocks"], metrics["difference"], metrics["interval"]) == (
        4,
        2,
        1.0,
        [1.0, 1.0],
    )
    probes = np.load(out / "probes.npy", allow_pickle=False)
    assert probes.shape == (4, 55)
    assert probes[:, 1].tolist() == [0, 0, 1, 1]
    with pytest.raises(FileExistsError):
        bm.main(args)


@pytest.mark.parametrize("ends", [[0, 2, 1], [1, 1, 1], [0.0, 1.0, 1.0], [0, 1]])
def test_reject_malformed_reference_splits(tmp_path, ends):
    path = tmp_path / "bad.npz"
    np.savez(path, refs=np.zeros((1, 9)), ends=ends)
    with pytest.raises(ValueError, match="reference bundle"):
        bm.pack(path, {"sha256": sha256(path.read_bytes()).hexdigest(), "chunks": [{}, {}]})
