import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from scrollsignal import sources


def test_only_known_weights_opened_after_verification(tmp_path, monkeypatch):
    src = tmp_path / "weights.pth"
    src.write_bytes(b"wrong file")
    read = Mock()
    monkeypatch.setattr(torch, "load", read)
    with pytest.raises(ValueError, match="SHA256"):
        sources.open_reader(src, "cpu")
    read.assert_not_called()


def test_restricted_loading_and_finite_weights(tmp_path, monkeypatch):
    src = tmp_path / "weights.pth"
    src.write_bytes(b"test")
    sha = hashlib.sha256(b"test").hexdigest()
    reader = Mock()
    load = Mock(return_value={"model": {"_orig_mod.value": torch.tensor([1.0])}})
    monkeypatch.setattr(sources, "Reader", reader)
    monkeypatch.setattr(torch, "load", load)
    sources.load_pinned(src, "cpu", sha)
    assert load.call_args.kwargs["weights_only"] is True
    assert load.call_args.kwargs["map_location"] == "cpu"
    assert list(reader.call_args.args[0]) == ["value"]
    for wrong in (1, torch.tensor([float("nan")]), torch.ones(4, dtype=torch.float64)):
        load.return_value = {"model": {"x": wrong}}
        with pytest.raises(ValueError):
            sources.load_pinned(src, "cpu", sha)


def test_thirteen_official_volumes_plus_two_benchmark_lines():
    names = sources.centres()
    assert len(names) == 15 and all(s.startswith("PHerc") for s in names)
    for k, v in names.items():
        assert v["scroll"] == k and v["scan"] in v["volume"]
        assert len(v["sha256"]) == 64
        assert k in v["file"] and (v["file"].startswith("lines/") or k == "PHerc0139")
        assert v["points"] >= 2 and v["credit"] and v["licence"]


def test_fetch_never_replaces_existing_or_saves_bad_bytes(tmp_path, monkeypatch):
    sha = hashlib.sha256(b"good").hexdigest()
    target = tmp_path / "data"
    fake = Mock()

    def write_arg(command, **kw):
        assert command[0] == "curl" and command[-1].startswith("https://huggingface.co/")
        assert kw["check"] and "--proto-redir" in command
        Path(command[command.index("--output") + 1]).write_bytes(fake())

    monkeypatch.setattr(sources.subprocess, "run", write_arg)
    fake.return_value = b"bad"
    url = "https://huggingface.co/plausible/weights"
    with pytest.raises(ValueError, match="SHA256"):
        sources.fetch(target, url, sha)
    assert not target.exists() and not list(tmp_path.iterdir())
    fake.return_value = b"good"
    sources.fetch(target, url, sha)
    sources.fetch(target, url, sha)
    assert target.read_bytes() == b"good" and fake.call_count == 2
    target.write_bytes(b"mine")
    with pytest.raises(ValueError):
        sources.fetch(target, url, sha)
    assert target.read_bytes() == b"mine" and fake.call_count == 2


def test_only_pinned_source_hosts(tmp_path):
    for url in ("file:///etc", "http://huggingface.co/abc", "https://huggingface.co.bad.site/a"):
        with pytest.raises(ValueError):
            sources.fetch(tmp_path / "data", url, "0" * 64)


def test_fetch_study_centre_only(tmp_path, monkeypatch):
    fn = Mock()
    monkeypatch.setattr(sources, "fetch", fn)
    sources.prepare(tmp_path, "PHerc0841", line_only=True)
    assert len(fn.call_args_list) == 1 and fn.call_args.args[0] == tmp_path / "PHerc0841.json"
    with pytest.raises(ValueError):
        sources.prepare(tmp_path, "fake")
