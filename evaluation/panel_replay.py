"""Optional: recompute a single display plane from CT, without using the labels."""

import argparse
import io
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scrollsignal.cli import device_for
from scrollsignal.frame import Centreline
from scrollsignal.sources import centres, fetch, load_pinned, open_reader, verified
from scrollsignal.volume import score_cube

from .benchmark import LOSO_SHA, LOSO_URL, chunk

TABLE = Path(__file__).with_name("panels.json")


def crops(records, cache, download):
    manifest = {tuple(map(int, row["key"].split("/")[-3:])): row for row in records}

    @lru_cache(maxsize=64)
    def load(tile):
        return chunk(cache, manifest[tile], download)

    def read(origin):
        data = np.empty((128,) * 3, "u1")
        for offset in product((0, 64), repeat=3):
            start = np.add(origin, offset)
            source = load(tuple(start // 128))
            dst = tuple(slice(k, k + 64) for k in offset)
            src = tuple(slice(k, k + 64) for k in start % 128)
            data[dst] = source[src]
        return data

    return read


def direction(folder, tag):
    if tag == "0":
        return lambda origin: np.array([0.0, 1.0, 0.0])
    scroll = "PHerc0139" if tag.startswith("w") else "PHerc0841"
    blob = verified(folder / (scroll + ".json"), centres()[scroll]["sha256"])
    line = Centreline.from_dict(json.loads(blob))
    return lambda origin: line.toward(np.array(origin) + 63.5)


def sample(points, normals, predict):
    """Interpolate completed fields and their weights at each of seven depths."""
    sites = points[..., None, :] + normals[..., None, :] * np.arange(-3, 4)[:, None]
    xyz = sites.reshape(-1, 3)
    cells = np.floor(xyz / 64).astype(int)
    # Assign each query to the eight half-stride crops that cover it.
    keys, group = np.unique(cells, axis=0, return_inverse=True)
    order = np.argsort(group, kind="stable")
    partitions = np.split(order, np.cumsum(np.bincount(group))[:-1])
    work = {}
    for cell, index in zip(keys, partitions, strict=True):
        for shift in product((-1, 0), repeat=3):
            origin = tuple((cell + shift) * 64)
            work.setdefault(origin, []).append(index)
    acc = np.zeros((len(xyz), 2))
    for i, origin in enumerate(sorted(work)):
        if i % 50 == 0:
            print(i, len(work), flush=True)
        ink, weight = predict(origin)
        index = np.concatenate(work[origin])
        query = (xyz[index] - origin).T
        support = map_coordinates(weight, query, order=1)
        acc[index, 0] += support
        acc[index, 1] += support * map_coordinates(ink, query, order=1)
    if not np.isfinite(acc).all() or np.any(acc[:, 0] <= 0):
        raise ValueError("Missing display support")
    return (acc[:, 1] / acc[:, 0]).astype("f").reshape(*points.shape[:2], 7).mean(axis=2)


def main(argv=None):
    table = json.loads(TABLE.read_bytes())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=sorted(table))
    p.add_argument("reader", choices=("loso", "v3"))
    p.add_argument("variant", choices=("straight", "curved"))
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--references", type=Path, default=Path("references"))
    p.add_argument("--cache", type=Path, default=Path("ct-cache"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    record = table[args.name]
    data = verified(args.references / f"panel-{args.name}.npz", record["sha256"])
    key = args.reader + "_" + args.variant
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        if key not in z:
            p.error("V3 panels exist for 2, 3 and 4 only.")
        points, normals, reference = z["points"], z["normals"], z[key]
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(min(3, torch.get_num_threads()))
    device = device_for(args.device)
    line = direction(args.assets, args.name)
    if args.reader == "v3":
        reader = open_reader(args.assets / "reader-v3.pth", device)
    else:
        path = args.assets / "base_seed43.pth"
        if args.download:
            args.assets.mkdir(exist_ok=True, parents=True)
            fetch(path, LOSO_URL, LOSO_SHA)
        reader = load_pinned(path, device, LOSO_SHA)
    image = crops(record["chunks"], args.cache, args.download)
    amount = 0.65 if args.variant == "curved" else 0.0

    def predict(origin):
        return score_cube(image(origin), line(origin), reader, bend=amount)

    output = sample(points, normals, predict)
    with args.out.open("xb") as f:
        np.save(f, output, allow_pickle=False)
    delta = np.abs(output - reference)
    print("Mean absolute error", float(delta.mean()), "maximum", float(delta.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
