"""Parallel, smoothly deformed sampling sheets from a single CT cube.

These are virtual sampling coordinates, never precomputed segmentations.
The parallel slices span *all* depths, including the air between sheets.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, map_coordinates


def integrate(dv, du, penalty=0.001):
    """Solve a regularised least squares gradient fit with free boundary."""
    b = np.zeros_like(dv)
    rv = (dv[..., 1:, :] + dv[..., :-1, :]) * 0.5
    ru = (du[..., :, 1:] + du[..., :, :-1]) * 0.5
    b[..., 1:, :] += rv
    b[..., :-1, :] -= rv
    b[..., :, 1:] += ru
    b[..., :, :-1] -= ru
    m, n = b.shape[-2:]
    ev = 4 * np.sin(np.arange(m) * np.pi / (2 * m)) ** 2
    eu = 4 * np.sin(np.arange(n) * np.pi / (2 * n)) ** 2
    diag = ev[:, None] + eu[None, :] + penalty
    diag[0, 0] = 1.0
    coeff = dctn(b, axes=(-2, -1), norm="ortho")
    coeff[..., 0, 0] = 0.0
    return idctn(coeff / diag.astype(b.dtype), axes=(-2, -1), norm="ortho")


def monotone(height, centers):
    """Resolve folds symmetrically, keeping at least 20% of nominal spacing."""
    floor = centers[:, None, None] * 0.2
    shifted = height - floor
    top = np.maximum.accumulate(shifted, axis=0)
    bottom = np.minimum.accumulate(shifted[::-1], axis=0)[::-1]
    return (top + bottom) * 0.5 + floor


def trace(x, centers, *, iterations=3, cell=4, radius=1.8, penalty=0.001):
    """Estimate a family of ordered surfaces at nominal depths in the local frame."""
    side = x.shape[0]
    if x.shape != (side,) * 3 or side % cell or iterations < 1:
        raise ValueError("Expected a cube with an integer number of cells")
    n = side // cell
    grad = np.gradient(gaussian_filter(x, 0.75, output=np.float32))

    def moment(a):
        avg = (a * grad[0]).reshape(n, cell, n, cell, n, cell).mean(axis=(1, 3, 5))
        return gaussian_filter(avg, (0.85, radius, radius))

    dd = moment(grad[0])
    divisor = dd + (0.025 * dd.mean() + 1e-6)
    slopes = [np.clip(-moment(g) / divisor, -0.75, 0.75) * cell for g in grad[1:]]
    offset = 0.5 * (cell - 1)
    centers = np.asarray(centers, np.float32)
    base = centers[:, None, None]
    depth = np.broadcast_to(base, (len(centers), n, n)).copy()
    coord = np.indices(depth.shape, dtype=np.float32)
    for _ in range(iterations):
        coord[0] = (depth - offset) / cell
        dv, du = (map_coordinates(a, coord, order=1, mode="nearest") for a in slopes)
        z = integrate(dv, du, penalty)
        depth = monotone(base + np.clip(z, -side / 8.0, side / 8.0), centers)
    yy, xx = (np.indices((side, side), dtype=np.float32) - offset) / cell
    grid = np.stack(
        np.broadcast_arrays(np.arange(len(centers), dtype=np.float32)[:, None, None], yy, xx)
    )
    return map_coordinates(depth, grid, order=1, mode="nearest")


def torch_robust(stacks):
    """Same per-patch operation as reader.robust, without leaving the device."""
    a = stacks.flatten(1)
    q = a.new_tensor([0.01, 0.50, 0.99])
    lo, mid, hi = torch.quantile(a, q, dim=1, keepdim=True).unbind(0)
    d = torch.clamp(a, min=lo, max=hi) - mid
    scale = torch.quantile(d.abs(), 0.5, dim=1, keepdim=True) * 1.4826
    scale = torch.where(scale >= 1.0e-6, scale, a.std(dim=1, correction=0, keepdim=True))
    scale = torch.where(scale >= 1.0e-6, scale, (hi - lo) * 0.5)
    scale = torch.where(scale >= 1.0e-6, scale, torch.ones_like(scale))
    return (d / scale).view_as(stacks)


def gather(ct, frame, depths, *, tilt=True):
    """Sample each stack directly from the raw cube in one interpolation."""
    center = frame.center
    axis = torch.arange(frame.side, device=ct.device, dtype=ct.dtype) - center
    v = axis[None, None, :, None]
    u = axis[None, None, None, :]
    d = depths.unsqueeze(1) - center
    k = torch.arange(-8, 9, device=ct.device, dtype=ct.dtype)[None, :, None, None]
    if tilt:
        dv, du = torch.gradient(depths, dim=(1, 2))
        k = k * torch.rsqrt(1 + dv.square() + du.square()).unsqueeze(1)
        v = v - k * dv.unsqueeze(1)
        u = u - k * du.unsqueeze(1)
    coords = torch.stack(torch.broadcast_tensors(d + k, v, u), dim=-1)
    axes = torch.tensor(frame.axes[:, ::-1].copy(), dtype=ct.dtype, device=ct.device)
    query = (coords @ (axes / center)).flatten(0, 1).unsqueeze(0)
    stack = F.grid_sample(
        ct[None, None], query, mode="bilinear", padding_mode="reflection", align_corners=True
    )
    return stack[0, 0].reshape(len(depths), 17, frame.side, frame.side)
