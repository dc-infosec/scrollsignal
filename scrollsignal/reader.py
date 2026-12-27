"""Inference-only implementation of the Vesuvius hybrid 3D/2D reader.

Topology and pretrained parameters come from the Vesuvius Challenge and
TequilaYuen. See NOTICE for sources and the distinct licenses for code and weights.
No metadata or parameters are shared between input crops during inference.
"""

import numpy as np
import torch
import torch.nn.functional as F

BLOCKS = (1, 3, 4, 6, 6, 6)


def robust(patches):
    """Normalise each stack independently using the reader's 1–99% robust MAD."""
    a = np.asarray(patches, dtype=np.float32)
    if a.ndim != 4 or a.shape[1] != 17 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("Expected finite B x 17 x H x W data")
    axes = (1, 2, 3)
    lo, mid, hi = np.percentile(a, [1, 50, 99], axis=axes, keepdims=True).astype(np.float32)
    d = np.clip(a, lo, hi) - mid
    scale = np.median(np.abs(d), axis=axes, keepdims=True) * 1.4826
    if np.any(scale < 1.0e-6):
        std = np.std(a, axis=axes, keepdims=True, dtype=np.float64).astype(np.float32)
        scale = np.where(scale < 1.0e-6, std, scale)
        scale = np.where(scale < 1.0e-6, (hi - lo) * 0.5, scale)
        scale = np.where(scale < 1.0e-6, 1.0, scale)
    return d / scale


class Reader:
    """A stateless evaluator accepting only a tensor state dictionary."""

    def __init__(self, state, device="cpu"):
        self.device = torch.device(device)
        tensors = {k: v for k, v in state.items() if ".all_modules." not in k}
        if len(tensors) != 264 or "network.task_heads.ink.weight" not in tensors:
            raise ValueError("Not a 9 µm hybrid reader checkpoint")
        if any(type(t) is not torch.Tensor or t.dtype != torch.float32 for t in tensors.values()):
            raise TypeError("Expected plain float32 tensors")
        self.w = {k: v.detach().to(self.device) for k, v in tensors.items()}

    def _norm(self, x, key):
        return F.instance_norm(x, weight=self.w[key + ".weight"], bias=self.w[key + ".bias"])

    def _fuse(self, x):
        root = "depth_fusion.features."
        h = x.unsqueeze(1)
        for i in (0, 3):
            h = F.conv3d(h, self.w[f"{root}{i}.weight"], padding=1)
            h = F.leaky_relu(self._norm(h, f"{root}{i + 1}"))
        key = "depth_fusion.attention_logits."
        att = F.conv3d(h, self.w[key + "weight"], self.w[key + "bias"])
        soft = (h * F.softmax(att, dim=2)).sum(dim=2)
        return torch.cat((soft, h.amax(dim=2)), dim=1)

    def _unit(self, x, key, stride=1, skip=False):
        y = F.conv2d(
            x,
            self.w[key + ".conv.weight"],
            self.w.get(key + ".conv.bias"),
            stride=stride,
            padding=0 if skip else 1,
        )
        return self._norm(y, key + ".norm")

    @torch.inference_mode()
    def logits(self, x):
        """Compute ink logits for normalised B x 17 x H x W stacks."""
        if (
            x.ndim != 4
            or x.shape[1] != 17
            or min(x.shape[2:]) < 64
            or x.shape[2] % 32
            or x.shape[3] % 32
        ):
            raise ValueError("Expected 17 layers and spatial multiples of 32 >=64")
        enc = "network.shared_encoder."
        h = F.leaky_relu(self._unit(self._fuse(x), enc + "stem.convs.0"))
        skips = []
        for i, blocks in enumerate(BLOCKS):
            for j in range(blocks):
                part = f"{enc}stages.{i}.blocks.{j}."
                stride = 2 if i and j == 0 else 1
                residual = h
                if stride == 2:
                    residual = F.avg_pool2d(h, 2)
                    if part + "skip.1.conv.weight" in self.w:
                        residual = self._unit(residual, part + "skip.1", skip=True)
                y = F.leaky_relu(self._unit(h, part + "conv1", stride))
                h = F.leaky_relu(self._unit(y, part + "conv2") + residual)
            skips.append(h)
        dec = "network.shared_decoder."
        for i, side in enumerate(reversed(skips[:-1])):
            key = f"{dec}transpconvs.{i}."
            up = F.conv_transpose2d(h, self.w[key + "weight"], self.w[key + "bias"], stride=2)
            h = F.leaky_relu(self._unit(torch.cat((up, side), dim=1), f"{dec}stages.{i}.convs.0"))
        head = "network.task_heads.ink."
        return F.conv2d(h, self.w[head + "weight"], self.w[head + "bias"])[:, 0]

    def predict(self, stacks, batch=4):
        """Score unnormalised stacks without mixing their statistics."""
        if not len(stacks) or batch < 1:
            raise ValueError("Empty input or invalid batch size")
        out = []
        for i in range(0, len(stacks), batch):
            x = torch.from_numpy(robust(stacks[i : i + batch])).to(self.device)
            p = self.logits(x).cpu().numpy()
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite reader output")
            out.append(p)
        return np.concatenate(out)
