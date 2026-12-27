"""Orient CT crops without any surface, using the optional allowed centre line."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter


@dataclass(frozen=True)
class Centreline:
    points: np.ndarray

    @classmethod
    def from_dict(cls, obj):
        a = np.asarray([[p[k] for k in "zyx"] for p in obj["control_points"]], dtype=np.float64)
        if len(a) < 2 or not np.isfinite(a).all():
            raise ValueError("At least two finite centre points are needed")
        a = a[np.argsort(a[:, 0])]
        if np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError("Expected different heights")
        return cls(a)

    def toward(self, zyx):
        """Displacement to the centre at the crop's middle slice."""
        z, y, x = zyx
        heights, rows, cols = self.points.T
        return np.array([0.0, np.interp(z, heights, rows) - y, np.interp(z, heights, cols) - x])


def stack_indices(side, stride):
    """Fully supported 17-slice stacks equally spaced throughout the crop."""
    if stride < 1 or side < 17:
        raise ValueError("Invalid stack spacing or crop depth")
    return np.arange(0, side - 16, stride)[:, None] + np.arange(17)[None, :]


@dataclass(frozen=True)
class Frame:
    axes: np.ndarray
    side: int

    @property
    def center(self):
        return 0.5 * (self.side - 1)

    @classmethod
    def estimate(cls, ct, toward):
        """Find the dominant layer normal using only derivatives inside the crop.

        The optional umbilicus is used only to choose between n and -n.
        The other two axes follow scan depth and the transverse direction.
        """
        if ct.ndim != 3 or len(set(ct.shape)) != 1 or ct.shape[0] < 17:
            raise ValueError("Expected a cubic 3-D array with at least 17 layers")
        sm = gaussian_filter(ct, 0.85, output=np.float32)
        g = np.stack([d[1:-1:2, 1:-1:2, 1:-1:2].ravel() for d in np.gradient(sm)])
        _, basis = np.linalg.eigh(g @ g.T)
        n = basis[:, -1].astype(np.float64)
        if n @ toward < 0:
            n = -n
        n /= np.linalg.norm(n)
        along = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.99 else np.array([0.0, 1.0, 0.0])
        along -= np.dot(along, n) * n
        along /= np.linalg.norm(along)
        return cls(np.stack((n, along, np.cross(along, n))), ct.shape[0])

    def project(self, zyx):
        return (np.asarray(zyx) - self.center) @ self.axes.T + self.center

    def _rotate(self, arr, matrix, mode, cval):
        if arr.shape != (self.side,) * 3:
            raise ValueError("Rotation expects one matching volume")
        offset = self.center * (1.0 - matrix.sum(axis=1))
        return affine_transform(
            arr, matrix, offset, output=np.float32, order=1, mode=mode, cval=cval, prefilter=False
        )

    def from_ct(self, ct):
        return self._rotate(ct, self.axes.T, "reflect", 0.0)

    def to_ct(self, result, fill=0.0):
        return self._rotate(result, self.axes, "constant", fill)
