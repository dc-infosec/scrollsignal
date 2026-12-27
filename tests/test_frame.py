import numpy as np
import pytest
from scrollsignal.frame import Centreline, Frame, stack_indices


def test_umbilicus_xyz_reads_and_interpolates_in_zyx():
    obj = {"control_points": [{"x": 2, "y": 7, "z": 8}, {"x": -4, "y": 5, "z": 4}]}
    c = Centreline.from_dict(obj)
    np.testing.assert_allclose(c.toward([6, 5, 8]), [0, 1, -9])
    np.testing.assert_allclose(c.toward([1, 4, 0]), [0, 1, -4])
    with pytest.raises(ValueError):
        Centreline.from_dict({"control_points": [{"x": 2, "y": 7, "z": 8}] * 2})


def test_axes_change_sign_together_and_the_result_is_invertible():
    side = 64
    z, y, x = np.indices((side,) * 3, dtype=np.float32)
    a = 60.0 + 35.0 * np.sin((y + x * 0.5 - z * 0.25) * 0.55)
    f = Frame.estimate(a, (0, 1, 0))
    unit = np.array([-0.25, 1.0, 0.5]) / np.sqrt(1.3125)
    np.testing.assert_allclose(f.axes[0], unit, atol=0.02)
    assert f.axes[1, 0] > 0.9
    np.testing.assert_allclose(f.axes @ f.axes.T, np.eye(3), atol=1.0e-6)
    assert np.linalg.det(f.axes) == pytest.approx(-1.0)
    other = Frame.estimate(a, (0, -1, 0))
    np.testing.assert_allclose(other.axes, f.axes * np.array([[-1], [1], [-1]]))
    np.testing.assert_allclose(
        f.to_ct(f.from_ct(a))[25:39, 25:39, 25:39], a[25:39, 25:39, 25:39], atol=4
    )
    centre = np.array([31.5] * 3)
    np.testing.assert_allclose(f.project(centre), centre)
    with pytest.raises(ValueError):
        Frame.estimate(a[:50], (1, 0, 0))


def test_dimension_order_and_stack_indices():
    z, y, x = np.indices((64,) * 3, dtype=np.float32)
    f = Frame.estimate(y, (0, 1, 0))
    np.testing.assert_array_equal(f.from_ct(z + 2 * x + 3 * y), y + 2 * x + 3 * z)
    ids = stack_indices(64, 3)
    assert ids.shape[1] == 17 and ids.min() >= 0 and ids.max() < 64
    assert np.all(np.diff(ids, axis=1) == 1)
    assert np.all(np.diff(ids[:, 8]) == 3)
    with pytest.raises(ValueError):
        stack_indices(64, 0)
