"""Dense ink scoring with a single raw crop and the permitted centre-line direction."""

import numpy as np
import torch
import torch.nn.functional as F

from .bend import gather, torch_robust, trace
from .frame import Frame, stack_indices


def to_depth(heights, values):
    """Invert each ordered ray and interpolate at integer voxel depths."""
    planes, side, _ = heights.shape
    h = heights.flatten(1).T.contiguous()
    a = values.flatten(1).T.contiguous()
    z = torch.arange(side, device=h.device, dtype=h.dtype)[None].expand(side * side, -1).contiguous()
    k = (torch.searchsorted(h, z) - 1).clamp(0, planes - 2)
    left = h.gather(1, k)
    right = h.gather(1, k + 1)
    mix = ((z - left) / (right - left)).clamp(0.0, 1.0)
    dense = torch.lerp(a.gather(1, k), a.gather(1, k + 1), mix)
    return dense.T.reshape(side, side, side).contiguous()


def local_score(values):
    """Pool close votes and attenuate responses also strong on nearby sheets.

    The sigmoid only maps a local contrast measure to a bounded display scale.
    It is not a calibrated estimate of the probability of ink.
    """
    side = values.shape[0]
    z = torch.arange(-7, 8, dtype=values.dtype, device=values.device)
    g = torch.exp(-0.5 * (z / 2.4).square())
    g = g / g.sum()
    # Equivalent to smoothing first, then subtracting two flanking traces.
    filt = F.pad(g, (7, 7)) - 0.25 * (F.pad(g, (0, 14)) + F.pad(g, (14, 0)))
    columns = values.permute(1, 2, 0).reshape(-1, 1, side)
    out = F.conv1d(F.pad(columns, (14, 14), mode="replicate"), filt[None, None])
    return torch.sigmoid((out.view(side, side, side).permute(2, 0, 1) + 0.125) * 5.0)


def to_world(scores, frame):
    """Recover the raw ZYX frame. The local support falls to zero at cut faces."""
    device = scores.device
    dtype = scores.dtype
    side = frame.side
    axis = torch.arange(side, device=device, dtype=dtype)
    distance = torch.minimum(axis, side - 1 - axis)
    weight = (distance / 13).clamp(0, 1)
    face = weight[:, None, None] * weight[None, :, None] * weight[None, None, :]
    interior = ((distance - 8) / 12).clamp(0, 1)
    support = interior[:, None, None] * weight[None, :, None] * weight[None, None, :]
    mat = torch.tensor(frame.axes[::-1, ::-1].copy(), device=device, dtype=dtype)
    pair = torch.stack((scores, support), dim=0).unsqueeze(0)
    grid = F.affine_grid(F.pad(mat, (0, 1))[None], pair.shape, align_corners=True)
    result = F.grid_sample(pair, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    data = torch.stack((result[0, 0].clamp(0, 1), result[0, 1] * face))
    out = data.cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite output from the model")
    return out[0], out[1]


@torch.inference_mode()
def score_cube(ct, toward, reader, *, step=3, batch=6, bend=0.65):
    """Return a bounded 3-D prediction and weights for simple crop blending."""
    side = ct.shape[0]
    if (
        ct.shape != (side,) * 3
        or not 64 <= side <= 256
        or side % 32
        or ct.dtype != np.uint8
        or batch < 1
        or not 1 <= step <= 8
        or not 0 <= bend <= 1
    ):
        raise ValueError("Invalid CT cube or sampling parameters")
    toward = np.asarray(toward, dtype=np.float64)
    if toward.shape != (3,) or not np.isfinite(toward).all():
        raise ValueError("Expected a finite three-vector to the centre")
    if ct.min() == ct.max():
        return np.zeros_like(ct, dtype=np.float32), np.ones_like(ct, dtype=np.float32)
    frame = Frame.estimate(ct, toward)
    centers = stack_indices(side, step)[:, 8].astype(np.float32)
    base = centers[:, None, None]
    if bend:
        depth = trace(frame.from_ct(ct), centers)
        # Taper displacements at the first and last plane to cover every ray.
        room = np.minimum(base - 8, side - 9 - base)
        heights = base + np.clip(bend * (depth - base), -0.75 * room, 0.75 * room)
    else:
        heights = np.broadcast_to(base, (len(centers), side, side)).copy()
    if np.any(np.diff(heights, axis=0) <= 0):
        raise ValueError("Sampling planes crossed")
    a = torch.tensor(ct, dtype=torch.float32, device=reader.device)
    h = torch.tensor(heights, dtype=torch.float32, device=reader.device)
    logits = []
    for sub in h.split(batch):
        stacks = gather(a, frame, sub, tilt=bool(bend))
        logits.append(reader.logits(torch_robust(stacks)))
    raw = to_depth(h, torch.cat(logits))
    return to_world(local_score(raw), frame)
