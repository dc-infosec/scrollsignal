"""Build a small, real CT example from eight pinned PHerc0841 chunks."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import zarr
from scrollsignal.sources import centres, verified

from .benchmark import chunk

START = (110, 31, 28)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--cache", type=Path, default=Path("ct-cache"))
    p.add_argument("--download", action="store_true", help="Allow up to 16 MiB of missing CT chunks")
    args = p.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = verified(args.assets / "PHerc0841.json", centres()["PHerc0841"]["sha256"])
    line = json.loads(raw)["control_points"]
    points = [{d: point[d] - k * 128 for d, k in zip("zyx", START, strict=True)} for point in line]
    args.cache.mkdir(exist_ok=True, parents=True)
    records = json.loads(Path(__file__).with_name("panels.json").read_bytes())["3"]["chunks"]
    by_index = {tuple(map(int, row["key"].split("/")[-3:])): row for row in records}
    data = np.empty((256,) * 3, dtype=np.uint8)
    for shift in product((0, 1), repeat=3):
        tile = tuple(np.add(START, shift))
        dest = tuple(slice(q * 128, (q + 1) * 128) for q in shift)
        data[dest] = chunk(args.cache, by_index[tile], args.download)
    args.output.mkdir()
    zarr.create_array(args.output / "scan.zarr", data=data, chunks=(128,) * 3, zarr_format=2)
    (args.output / "line.json").write_text(json.dumps({"control_points": points}) + "\n")
    print("PHerc0841 original ZYX origin", tuple(q * 128 for q in START))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
