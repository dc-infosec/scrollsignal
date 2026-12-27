"""Stream the same local 3D ink predictor over a volume or an absolute z range."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import zarr

from .frame import Centreline
from .sources import WEIGHT_SHA, centres, open_reader, prepare
from .tiling import HALF, Region, crops, planes
from .volume import score_cube


def device_for(choice):
    supported = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if choice == "auto":
        return next(d for d, ok in supported.items() if ok)
    if not supported[choice]:
        raise RuntimeError(f"No {choice} device available")
    return choice


def inputs(args):
    src = args.ct.resolve(strict=True)
    target = args.output.resolve()
    if src == target or src in target.parents or target in src.parents:
        raise ValueError("Keep source and output stores separate")
    if target.exists():
        raise FileExistsError("Please choose a new output path")
    a = zarr.open_array(src, mode="r")
    roi = Region.resolve(a.shape, args.z, args.box)
    if a.dtype != np.uint8:
        raise ValueError("Supply an original level-0 uint8 ZYX array")
    if not 0 < args.voxel_um * 2 * HALF <= 2500:
        raise ValueError("A prediction crop must be at most 2.5 mm per side")
    raw = args.line.read_bytes()
    center = Centreline.from_dict(json.loads(raw))
    return a, roi, center, hashlib.sha256(raw).hexdigest(), target


def infer(args):
    a, roi, line, line_sha, dest = inputs(args)
    count = crops(roi)
    print(
        f"ZYX {roi.low} to {roi.high} exclusive. {count:,} crops, {math.prod(roi.shape):,} output bytes before compression.",
        flush=True,
    )
    if args.plan:
        return
    device = device_for(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reader = open_reader(args.weights, device)
    # The destination is a fresh, local array. Consumers must check 'complete'.
    attrs = {
        "complete": False,
        "source_origin_zyx": list(roi.low),
        "source_shape_zyx": list(a.shape),
        "voxel_um": args.voxel_um,
        "crop_edge": 2 * HALF,
        "stride": HALF,
        "crops": count,
        "reader_sha256": WEIGHT_SHA,
        "line_sha256": line_sha,
        "scale": 1 / 255.0,
        "axes": ["z", "y", "x"],
        "signal": "ink contrast, uncalibrated",
        "device": device,
    }
    out = zarr.create_array(
        dest,
        shape=roi.shape,
        chunks=(HALF,) * 3,
        dtype="uint8",
        zarr_format=2,
        attributes=attrs,
        overwrite=False,
    )
    t = time.monotonic()
    done = 0

    def predict(ct, direction):
        nonlocal done
        result = score_cube(ct, direction, reader)
        done += 1
        if done == 1 or done % 100 == 0 or done == count:
            print(f"{done}/{count} crops   {time.monotonic() - t:.2f} s", flush=True)
        return result

    voxels = 0
    for sl, score in planes(a, line, predict, roi, voxel_um=args.voxel_um):
        out[sl] = np.rint(np.clip(score, 0, 1) * 255).astype(np.uint8)
        voxels += score.size
    if done != count or voxels != math.prod(roi.shape):
        raise RuntimeError("Unexpected number of crops or output voxels")
    out.attrs["complete"] = True
    print(f"Wrote {voxels:,} voxels to {dest}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare", help="fetch pinned reader weights and centre line, no CT")
    setup.add_argument("scroll", choices=sorted(centres()))
    setup.add_argument("--into", type=Path, default=Path("assets"))
    setup.add_argument("--line-only", action="store_true")
    run = commands.add_parser("infer", help="score a local level-0 Zarr array")
    run.add_argument("ct", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument(
        "--line", type=Path, required=True, help="umbilicus JSON in original voxel coordinates"
    )
    run.add_argument("--weights", type=Path, default=Path("assets") / "reader-v3.pth")
    run.add_argument(
        "--voxel-um", type=float, required=True, help="isotropic voxel edge length in micrometres"
    )
    span = run.add_mutually_exclusive_group()
    span.add_argument("--z", type=int, nargs=2, metavar=("START", "STOP"))
    span.add_argument("--box", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    run.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    run.add_argument(
        "--plan", action="store_true", help="count work only, without loading weights or writing output"
    )
    args = p.parse_args(argv)
    if args.action == "prepare":
        prepare(args.into, args.scroll, line_only=args.line_only)
        print(centres()[args.scroll]["volume"])
    else:
        infer(args)
    return 0
