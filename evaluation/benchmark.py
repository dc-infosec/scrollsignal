"""Run the registered ablations. Geometry scores completed fields, outside inference."""

import argparse
import io
import json
import re
from hashlib import sha256
from http.client import HTTPSConnection
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scrollsignal.cli import device_for
from scrollsignal.frame import Centreline, Frame
from scrollsignal.sources import centres, fetch, load_pinned, open_reader, verified
from scrollsignal.volume import score_cube

from .statistics import summarize

LOSO_URL = "https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/resolve/39eab1b26c7484c2975698b03d881049f9520af6/loso0139/base_seed43.pth"
LOSO_SHA = "004e99ffc50c474c2248c6f46afcdb3ef584de39347f1d973fbe6e1a4ba59ec1"
CATALOGUE = Path(__file__).with_name("cases.json")
HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
KEY = re.compile(
    r"PHerc(?:0139|0841|0500P2|1447)/volumes/[0-9]{14}-[0-9.]+um-1\.2m-[0-9]+keV-masked\.zarr/0/[0-9]+/[0-9]+/[0-9]+"
)
SIDE = 128


def read_object(key):
    connection = HTTPSConnection(HOST, timeout=45)
    try:
        connection.request("GET", "/" + key)
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"Unexpected CT response {response.status}")
        return response.read(SIDE**3 + 1)
    finally:
        connection.close()


def chunk(cache, row, download):
    name = row["key"]
    digest = row["sha256"]
    if not KEY.fullmatch(name) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Bad CT object reference")
    path = cache / digest
    new = not path.exists() and download
    data = read_object(name) if new else path.read_bytes()
    if len(data) != SIDE**3 or sha256(data).hexdigest() != digest:
        raise ValueError(f"CT object failed verification: {name}")
    if new:
        with path.open("xb") as out:
            out.write(data)
    return np.frombuffer(data, dtype=np.uint8).reshape((SIDE,) * 3)


def measure(ct, toward, reader, q, group, offset):
    """Predict both fields, then read both at the very same scoring coordinates."""
    fields = [score_cube(ct, toward, reader, bend=amount) for amount in (0.0, 0.65)]
    frame = Frame.estimate(ct, toward)
    a = q[(np.abs(q[:, :3] - 63.5) < 50.0).all(1)]
    center = a[:, :3] + offset * a[:, 3:6]
    mask = (np.abs(frame.project(center) - 63.5) < 53.0).all(1)
    keep = a[mask]
    pts = center[mask, None, :] + keep[:, None, 3:6] * np.arange(-12, 13)[None, :, None]
    samples = []
    for prediction, weight in fields:
        scores = map_coordinates(prediction, np.moveaxis(pts, -1, 0), order=1)
        w = map_coordinates(weight, center[mask].T, order=1)
        if not np.isfinite(scores).all() or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("Missing support at a selected scoring point")
        samples.append(scores)
    return np.column_stack(
        (keep[:, 8], np.full(len(keep), group), keep[:, 3:6] @ frame.axes[0], keep[:, 6:8], *samples)
    ).astype(np.float32)


def pack(path, item):
    data = verified(path, item["sha256"])
    with np.load(io.BytesIO(data), allow_pickle=False) as source:
        q, ends = source["refs"], source["ends"]
    if (
        q.ndim != 2
        or q.shape[1] != 9
        or not np.isfinite(q).all()
        or not np.isin(q[:, 8], [0, 1]).all()
        or ends.shape != (len(item["chunks"]) + 1,)
        or ends[0] != 0
        or ends[-1] != len(q)
        or ends.dtype.kind != "i"
        or (np.diff(ends) < 0).any()
    ):
        raise ValueError("Invalid reference bundle")
    return q, ends


def run_case(directory, cache, assets, name, item, reader, download):
    q, ends = pack(directory / (name + ".npz"), item)
    scroll = item["scroll"]
    if scroll != "PHerc0500P2":
        raw = verified(assets / (scroll + ".json"), centres()[scroll]["sha256"])
        line = Centreline.from_dict(json.loads(raw))
    rows = []
    for i, row in enumerate(item["chunks"]):
        ct = chunk(cache, row, download)
        key = np.array([int(n) for n in row["key"].split("/")[-3:]])
        delta = line.toward(key * SIDE + 63.5) if scroll != "PHerc0500P2" else np.array([0.0, 1.0, 0.0])
        if i % 20 == 0:
            print(name, i, len(item["chunks"]), flush=True)
        rows.append(measure(ct, delta, reader, q[ends[i] : ends[i + 1]], i, item["offset"]))
    return np.concatenate(rows)


def main(argv=None):
    table = json.loads(CATALOGUE.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(table))
    parser.add_argument("--references", type=Path, default=Path("references"))
    parser.add_argument("--cache", type=Path, default=Path("ct-cache"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow pinned study checkpoint and missing raw CT downloads",
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("Use a fresh output folder")
    item = table[args.name]
    device = device_for(args.device)
    torch.set_num_threads(min(3, torch.get_num_threads()))
    if item["study"] == "curvature":
        path = args.assets / "base_seed43.pth"
        if args.download:
            args.assets.mkdir(parents=True, exist_ok=True)
            fetch(path, LOSO_URL, LOSO_SHA)
        model = load_pinned(path, device, LOSO_SHA)
    elif item["study"] == "transfer":
        model = open_reader(args.assets / "reader-v3.pth", device)
    else:
        raise ValueError("Unknown study")
    args.cache.mkdir(exist_ok=True, parents=True)
    rows = run_case(args.references, args.cache, args.assets, args.name, item, model, args.download)
    stats = summarize(rows)
    args.out.mkdir()
    np.save(args.out / "probes.npy", rows, allow_pickle=False)
    (args.out / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(args.name, stats["n"], stats["straight"], stats["curved"], stats["interval"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
