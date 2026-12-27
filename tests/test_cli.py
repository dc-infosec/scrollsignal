import json
from unittest.mock import Mock

import numpy as np
import pytest
import zarr
from scrollsignal import cli


@pytest.fixture
def sample(tmp_path):
    a = np.random.default_rng(97).integers(0, 256, size=(72, 30, 77), dtype="u1")
    x = tmp_path / "origin.zarr"
    z = zarr.create_array(x, dtype="u1", shape=a.shape, chunks=(32, 32, 32), zarr_format=2)
    z[:] = a
    out = tmp_path / "prediction.zarr"
    line = tmp_path / "line.json"
    line.write_text(
        json.dumps({"control_points": [{"x": 50, "y": 44, "z": 0}, {"x": 51, "y": 48, "z": 50}]})
    )
    return (
        a,
        x,
        out,
        [
            "infer",
            str(x),
            str(out),
            "--line",
            str(line),
            "--weights",
            str(tmp_path / "model.pth"),
            "--voxel-um",
            "9.362",
            "--device",
            "cpu",
        ],
    )


def test_zarr_to_zarr_z_range(sample, monkeypatch):
    arr, x, out, argv = sample
    called = Mock(return_value="fixed")
    monkeypatch.setattr(cli, "open_reader", called)

    def identity(ct, toward, model):
        assert model == "fixed"
        assert ct.shape == (128, 128, 128)
        return ct.astype("f") / 255.0, np.ones_like(ct, dtype="f")

    monkeypatch.setattr(cli, "score_cube", identity)
    assert cli.main(argv + ["--z", "5", "70"]) == 0
    result = zarr.open_array(out, mode="r")
    assert result.dtype == np.uint8
    assert np.array_equal(result[:], arr[5:70])
    assert result.attrs["source_origin_zyx"] == [5, 0, 0]
    assert result.attrs["complete"] is True
    assert result.attrs["crops"] == 18
    with pytest.raises(FileExistsError):
        cli.main(argv)
    assert np.array_equal(zarr.open_array(x, mode="r")[:], arr)


def test_small_box_and_incomplete_flag(sample, monkeypatch):
    _a, _x, out, argv = sample
    monkeypatch.setattr(cli, "open_reader", lambda *a: None)
    monkeypatch.setattr(cli, "score_cube", Mock(side_effect=RuntimeError("interrupted")))
    with pytest.raises(RuntimeError):
        cli.main(argv + ["--box", "4", "12", "25", "27", "53", "74"])
    result = zarr.open_array(out, mode="r")
    assert result.attrs["complete"] is False
    assert result.shape == (8, 2, 21)


def test_no_creation_during_plan_or_invalid_inputs(sample, capsys):
    _a, x, out, argv = sample
    assert cli.main(argv + ["--plan"]) == 0
    assert "18" in capsys.readouterr().out
    assert not out.exists()
    for bad in (
        argv + ["--z", "0", "73"],
        argv + ["--voxel-um", "20"],
        argv + ["--voxel-um", "nan"],
        argv[:2] + [str(x / "new")] + argv[3:],
    ):
        with pytest.raises(ValueError):
            cli.main(bad)
    assert not out.exists()
    assert not (x / "new").exists()


def test_fetch_command(tmp_path, monkeypatch):
    setup = Mock()
    monkeypatch.setattr(cli, "prepare", setup)
    assert cli.main(["prepare", "PHerc0841", "--into", str(tmp_path)]) == 0
    setup.assert_called_once_with(tmp_path, "PHerc0841", line_only=False)


def test_invalid_device(monkeypatch):
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.backends.mps, "is_available", lambda: False)
    assert cli.device_for("auto") == "cpu"
    with pytest.raises(RuntimeError):
        cli.device_for("cuda")
    with pytest.raises(RuntimeError):
        cli.device_for("mps")
