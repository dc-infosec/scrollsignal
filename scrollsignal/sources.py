"""Content-pinned public resources. Running the model never fetches files."""

import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .reader import Reader

WEIGHT_URL = "https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth"
WEIGHT_SHA = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
LINES = "https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/resolve/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3/"


def centres():
    return json.loads(Path(__file__).with_name("centres.json").read_bytes())


def verified(path, digest):
    with path.open("rb") as source:
        raw = source.read(150_000_001)
    if len(raw) > 150_000_000 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA256 digest for {path.name}")
    return raw


def fetch(path, url, digest):
    """Explicit setup only. Check before making the download visible."""
    if not url.startswith("https://huggingface.co/"):
        raise ValueError("Expected an HTTPS Hugging Face resource")
    if path.exists():
        verified(path, digest)
        return
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / "received"
        subprocess.run(
            [
                "curl",
                "--disable",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-redirs",
                "6",
                "--max-filesize",
                "150000000",
                "--connect-timeout",
                "20",
                "--max-time",
                "300",
                "--retry",
                "2",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
        verified(tmp, digest)
        os.link(tmp, path)


def prepare(directory, scroll, *, line_only=False):
    items = centres()
    if scroll not in items:
        raise ValueError("Unknown scroll")
    directory.mkdir(parents=True, exist_ok=True)
    item = items[scroll]
    fetch(directory / (scroll + ".json"), LINES + item["file"], item["sha256"])
    if not line_only:
        fetch(directory / "reader-v3.pth", WEIGHT_URL, WEIGHT_SHA)


def load_pinned(path, device, digest):
    # Decode exactly the bytes we hashed. No unpickling of unpinned user files.
    blob = verified(path, digest)
    checkpoint = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    tensors = {}
    for name, value in checkpoint["model"].items():
        key = name.removeprefix("_orig_mod.")
        if ".all_modules." in key:
            continue
        if (
            key in tensors
            or type(value) is not torch.Tensor
            or value.dtype != torch.float32
            or not torch.isfinite(value).all().item()
        ):
            raise ValueError("Unsupported, repeated or non-finite reader tensor")
        tensors[key] = value.detach().contiguous()
    return Reader(tensors, device)


def open_reader(path, device):
    return load_pinned(path, device, WEIGHT_SHA)
