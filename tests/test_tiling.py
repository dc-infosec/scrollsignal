from itertools import product

import numpy as np
import pytest
from scrollsignal.frame import Centreline
from scrollsignal.tiling import Region, crops, planes, read_cube

LINE = Centreline.from_dict({"control_points": [{"x": 3, "y": 4, "z": 0}, {"x": 5, "y": 7, "z": 10}]})


def synthetic(ct, toward):
    grid = np.indices(ct.shape, dtype=np.float32)
    field = np.cos((ct.astype(np.float32) + grid[0] * 3 - grid[1] * 4 + grid[2] + toward[1]) * 0.03)
    return ((field + 1.0) * 0.5).astype(np.float32), (0.5 + grid[2] + grid[1] * grid[0]).astype(
        np.float32
    )


def exhaustive(ct, step):
    num = np.zeros(ct.shape, dtype="d")
    den = np.zeros_like(num)
    for origin in product(*[range(-step, m, step) for m in ct.shape]):
        box = tuple(slice(max(0, a), min(n, a + 2 * step)) for a, n in zip(origin, ct.shape))
        sub = tuple(slice(sl.start - a, sl.stop - a) for a, sl in zip(origin, box))
        cube = read_cube(ct, origin, step * 2)
        p, w = synthetic(cube, LINE.toward(np.array(origin) + step - 0.5))
        num[box] += p[sub] * w[sub]
        den[box] += w[sub]
    assert den.min() > 0
    return num / den


@pytest.mark.parametrize("shape", [(11, 14, 20), (3, 7, 9), (16, 16, 16), (1, 1, 1), (4, 4, 12)])
@pytest.mark.parametrize("stripe", [1, 2, 7])
def test_plane_stream_matches_all_overlaps(shape, stripe):
    a = np.random.default_rng(28).integers(0, 255, size=shape, dtype=np.uint8)
    truth = exhaustive(a, 4)
    for lo, hi in [
        ((0, 0, 0), shape),
        (tuple(q // 2 for q in shape), tuple(q // 2 + 1 for q in shape)),
        (tuple(q // 4 for q in shape), tuple(q - q // 4 for q in shape)),
    ]:
        roi = Region(lo, hi)
        seen = np.zeros(roi.shape, "i")
        out = np.empty(roi.shape, "f")
        calls = []

        def record(x, d, calls=calls):
            calls.append(x.shape)
            return synthetic(x, d)

        for sl, result in planes(a, LINE, record, roi, stripe=stripe, half=4):
            out[sl] = result
            seen[sl] += 1
        assert len(calls) == crops(roi, stripe, 4)
        assert set(calls) == {(8, 8, 8)}
        assert np.all(seen == 1)
        assert np.allclose(out, truth[tuple(map(slice, lo, hi))], atol=4e-7, rtol=0)


def test_raw_boundary_padding_uses_only_this_crop():
    source = np.arange(36 * 36 * 36, dtype=np.uint8).reshape(36, 36, 36)

    class Local:
        shape = source.shape
        dtype = source.dtype

        def __getitem__(self, sl):
            assert sl == (slice(0, 8), slice(8, 24), slice(24, 36))
            return source[sl]

    a = read_cube(Local(), (-8, 8, 24), 16)
    assert np.array_equal(a[8:, :, :12], source[:8, 8:24, 24:])
    assert np.array_equal(a[7, :, :12], source[1, 8:24, 24:])


@pytest.mark.parametrize("case", ["nan", "zero", "negative", "large", "shape"])
def test_invalid_predictions_do_not_appear_as_background(case):
    def invalid(x, d):
        p, w = synthetic(x, d)
        if case == "nan":
            p[0] = np.nan
        if case == "zero":
            w[:] = 0
        if case == "negative":
            w[1] = -1
        if case == "large":
            p[2] = 1.1
        if case == "shape":
            p = p[0]
        return p, w

    with pytest.raises(ValueError):
        list(planes(np.zeros((9, 9, 9), "u1"), LINE, invalid, Region((0, 0, 0), (2, 3, 4)), half=4))


def test_region_and_physical_units():
    shape = (400, 103, 202)
    assert Region.resolve(shape, None, None).shape == shape
    assert Region.resolve(shape, (7, 280), None).shape == (273, 103, 202)
    assert Region.resolve(shape, None, (0, 2, 1, 6, 0, 13)).shape == (2, 5, 13)
    for z, box in [
        ((3, 400), tuple(range(6))),
        ((100, 99), None),
        ((4, 405), None),
        ((-2, 40), None),
        (None, (1, 1, 2, 3, 2, 4)),
    ]:
        with pytest.raises(ValueError):
            Region.resolve(shape, z, box)
    with pytest.raises(ValueError):
        Region.resolve((12, 12), None, None)
    for pitch in (float("inf"), 0, -0.01, 20, 1000):
        with pytest.raises(ValueError):
            list(
                planes(
                    np.zeros((9, 9, 9), "u1"),
                    LINE,
                    synthetic,
                    Region((0, 0, 0), (2, 3, 4)),
                    voxel_um=pitch,
                )
            )
