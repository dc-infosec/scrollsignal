import json

import numpy as np
import pytest
import zarr
from evaluation import example


def test_pinned_miniature_aligns_zyx_and_translates_centerline(tmp_path, monkeypatch):
    seen = []

    def read(cache, item, download):
        assert not download
        key = item["key"]
        assert key.startswith("PHerc0841/volumes/20250821151531")
        z, y, x = map(int, key.split("/")[-3:])
        seen.append((z, y, x))
        return np.full((128,) * 3, (z - 110) * 4 + (y - 31) * 2 + x - 28, "u1")

    line = {"control_points": [{"z": 14100, "y": 4063, "x": 3841}, {"z": 14200, "y": 4068, "x": 3842}]}
    monkeypatch.setattr(example, "verified", lambda path, sha: json.dumps(line).encode())
    monkeypatch.setattr(example, "chunk", read)
    out = tmp_path / "sample"
    args = [str(out), "--cache", str(tmp_path)]
    assert example.main(args) == 0
    actual = zarr.open_array(out / "scan.zarr", mode="r")
    assert actual.shape == (256,) * 3
    assert actual[::128, ::128, ::128].ravel().tolist() == list(range(8))
    assert len(set(seen)) == 8
    local = json.loads((out / "line.json").read_text())
    assert local["control_points"][0] == {"z": 20, "y": 95, "x": 257}
    with pytest.raises(FileExistsError):
        example.main(args)
    assert len(seen) == 8
