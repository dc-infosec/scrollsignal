"""Overlapping fixed-lattice crops. Only the final scalar maps are blended."""

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np

HALF = 64


def bounded(shape, low, high):
    if (
        len(shape) != 3
        or len(low) != 3
        or len(high) != 3
        or any(
            isinstance(t, bool) or not isinstance(t, (int, np.integer)) for t in (*shape, *low, *high)
        )
        or any(not 0 <= a < b <= n for n, a, b in zip(shape, low, high, strict=True))
    ):
        raise ValueError("Expected a non-empty ZYX region inside the volume")


@dataclass(frozen=True)
class Region:
    low: tuple[int, int, int]
    high: tuple[int, int, int]

    @property
    def shape(self):
        return tuple(h - l for l, h in zip(self.low, self.high, strict=True))

    @classmethod
    def resolve(cls, shape, z=None, box=None):
        shape = tuple(shape)
        if z is not None and box is not None:
            raise ValueError("Choose a z interval or a box")
        if z is not None:
            if len(z) != 2:
                raise ValueError("Two z coordinates required")
            low = (z[0], 0, 0)
            high = (z[1], *shape[1:])
        elif box is not None:
            low = tuple(box[::2])
            high = tuple(box[1::2])
        else:
            low = (0, 0, 0)
            high = shape
        bounded(shape, low, high)
        return cls(low, high)


def read_cube(source, origin, side=2 * HALF):
    """Reflect at physical scan borders only. Never fetch a neighbouring halo."""
    sl = tuple(slice(max(0, i), min(i + side, n)) for i, n in zip(origin, source.shape, strict=True))
    array = np.asarray(source[sl])
    if array.dtype != np.uint8 or array.shape != tuple(s.stop - s.start for s in sl):
        raise ValueError("Expected a complete uint8 source block")
    pad = tuple((s.start - i, i + side - s.stop) for i, s in zip(origin, sl, strict=True))
    if any(a or b for a, b in pad):
        array = np.pad(array, pad, mode="reflect")
    return np.ascontiguousarray(array)


def spans(roi, stripe, half):
    if stripe < 1 or half < 1:
        raise ValueError("Invalid strip or crop size")
    ranges = [
        range(start // half, (end + half - 1) // half)
        for start, end in zip(roi.low, roi.high, strict=True)
    ]
    z, y, x = ranges
    for j, i in product(range(0, len(y), stripe), range(0, len(x), stripe)):
        yield z, y[j : j + stripe], x[i : i + stripe]


def crops(roi, stripe=8, half=HALF):
    return sum(prod(len(r) + 1 for r in tile) for tile in spans(roi, stripe, half))


def _trim(coord, shape, roi):
    src = []
    dest = []
    for a, n, u, v in zip(coord, shape, roi.low, roi.high, strict=True):
        lo = max(a, u)
        hi = min(a + n, v)
        src.append(slice(lo - a, hi - a))
        dest.append(slice(lo - u, hi - u))
    return tuple(src), tuple(dest)


def _check(p, w, shape):
    if (
        p.shape != shape
        or w.shape != shape
        or not np.isfinite(p).all()
        or not np.isfinite(w).all()
        or p.min() < 0
        or p.max() > 1
        or w.min() < 0
    ):
        raise ValueError("Invalid scalar prediction or blend weight")


def planes(source, line, predict, roi, *, stripe=8, half=HALF, voxel_um=9.362):
    """Yield disjoint regions as (relative ZYX slices, scores) for immediate writes.

    Retain only two adjacent half-crop planes of weighted votes. At boundaries
    between strips an identical crop may be recomputed to bound memory.
    """
    bounded(source.shape, roi.low, roi.high)
    if source.dtype != np.uint8 or not 0 < 2 * half * voxel_um <= 2500:
        raise ValueError("Need raw uint8 voxels and a crop of at most 2.5 mm")
    side = 2 * half
    for zs, ys, xs in spans(roi, stripe, half):
        ny, nx = len(ys) * half, len(xs) * half
        sums = np.zeros((2, side, ny, nx), np.float32)
        for z in range(zs.start - 1, zs.stop):
            for y, x in product(range(ys.start - 1, ys.stop), range(xs.start - 1, xs.stop)):
                origin = (z * half, y * half, x * half)
                ct = read_cube(source, origin, side)
                p, w = predict(ct, line.toward(np.array(origin) + half - 0.5))
                _check(p, w, ct.shape)
                j = (y - ys.start) * half
                i = (x - xs.start) * half
                dst = (
                    slice(None),
                    slice(max(0, j), min(ny, j + side)),
                    slice(max(0, i), min(nx, i + side)),
                )
                src = (
                    slice(None),
                    slice(max(0, -j), min(side, ny - j)),
                    slice(max(0, -i), min(side, nx - i)),
                )
                sums[0][dst] += p[src] * w[src]
                sums[1][dst] += w[src]
            if z >= zs.start:
                coord = (z * half, ys.start * half, xs.start * half)
                inside, sl = _trim(coord, (half, ny, nx), roi)
                den = sums[1][inside]
                if den.min() <= 0 or not np.isfinite(den).all():
                    raise ValueError("At least one target voxel has no finite support")
                values = sums[0][inside] / den
                if not np.isfinite(values).all():
                    raise ValueError("Unusable blended prediction")
                yield sl, values
            sums[:, :half] = sums[:, half:]
            sums[:, half:] = 0
