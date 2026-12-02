"""Separate-source encoders and dual-source cross-attention.

Residual blocks retain feature amplitudes. Attention normalizes matching
queries/keys, not values. Both sources share encoder parameters.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .control_layers import (
    SourceObservationEncoder, _SourceScaleEncoder, _require_image,
    local_statistics, gaussian_blur_rgb, ChannelCrossAttention,
    WindowCrossAttention, _validate_kv,
)


class SourceResidualBlock(nn.Module):
    """Two unnormalized 3x3 convolutions with a fixed residual scale."""

    def __init__(self, channels, residual_scale=0.1):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.body = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1),
                                  nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.residual_scale * self.body(x)


class SourceObservationEncoderV3(nn.Module):
    """Shared A/B encoders at 2/4/8, with one residual block per branch/scale.

    ``legacy`` transfers already initialized scale-2/4 modules without copying
    or resetting their weights. Separate-source lifts are deliberately created
    by a later method, after all modules shared between V3 and V3.1 exist.
    """

    def __init__(self, legacy, scales, *, residual_blocks=1, residual_scale=0.1,
                 statistics_windows=None, source_mode="aggregate"):
        super().__init__()
        if not isinstance(legacy, SourceObservationEncoder):
            raise ValueError("legacy must be an initialized SourceObservationEncoder")
        self.scales = dict(sorted(scales.items()))
        self.appearance, self.structure, self.rgb_bypass = (
            legacy.appearance, legacy.structure, legacy.rgb_bypass)
        self.epsilon, self.sigma = legacy.epsilon, legacy.sigma
        self.statistics_windows = statistics_windows or {2: 7, 4: 15, 8: 31}
        self.source_mode = source_mode
        self.appearance_encoders = legacy.appearance_encoders
        self.structure_encoders = legacy.structure_encoders
        for name, inputs in (("appearance", 6), ("structure", 4)):
            encoders = getattr(self, name + "_encoders")
            if not getattr(self, name):
                continue
            for scale, channels in self.scales.items():
                if str(scale) not in encoders:
                    encoders[str(scale)] = _SourceScaleEncoder(inputs, channels, scale)
            for key in list(encoders):
                if int(key) not in self.scales:
                    del encoders[key]
        for name in ("appearance", "structure"):
            setattr(self, name + "_residuals", nn.ModuleDict({
                str(scale): nn.Sequential(*[
                    SourceResidualBlock(channels // 2, residual_scale)
                    for _ in range(residual_blocks)])
                for scale, channels in self.scales.items()
            } if getattr(self, name) else {}))

    def initialize_separate_lifts(self):
        if self.source_mode != "separate" or hasattr(self, "appearance_lifts"):
            raise ValueError("Separate-source lifts can be initialized exactly once")
        for name in ("appearance", "structure"):
            setattr(self, name + "_lifts", nn.ModuleDict({
                str(scale): nn.Conv2d(channels // 2, channels, 1)
                for scale, channels in self.scales.items()
            } if getattr(self, name) else {}))

    def _encode(self, name, key, descriptor, batch):
        encoded = getattr(self, name + "_encoders")[key](descriptor)
        encoded = getattr(self, name + "_residuals")[key](encoded)
        if self.source_mode == "aggregate":
            return SourceObservationEncoder._symmetric(encoded, batch)
        encoded = getattr(self, name + "_lifts")[key](encoded)
        return tuple(encoded.split(batch, dim=0))

    def forward(self, a, b):
        _require_image(a, 3)
        if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
            raise ValueError("Source A/B must have identical shapes, devices and dtypes")
        if any(length < scale or length % scale for scale in self.scales
               for length in a.shape[-2:]):
            raise ValueError("Sources must have spatial sizes divisible by all observation scales")
        batch = a.shape[0]
        with torch.autocast(device_type=a.device.type, enabled=False):
            sources01 = (torch.cat((a, b), dim=0).float() + 1) * 0.5
            low = gaussian_blur_rgb(sources01, self.sigma) if self.appearance else None
        observations = {}
        for scale in self.scales:
            key = str(scale)
            mean, contrast, residual = local_statistics(
                sources01, self.statistics_windows[scale], self.epsilon)
            condition = {}
            if self.appearance:
                descriptor = torch.cat((2 * mean - 1, 2 * low - 1), dim=1)
                condition["appearance"] = self._encode("appearance", key, descriptor, batch)
            if self.structure:
                descriptor = torch.cat((residual, contrast), dim=1)
                condition["structure"] = self._encode("structure", key, descriptor, batch)
            if self.rgb_bypass:
                low_a, low_b = low.split(batch, dim=0)
                condition["rgb"] = F.avg_pool2d(low_a + low_b - 1, scale, scale)
            observations[key] = condition
        return observations


def _source_pair(condition, channels):
    if not isinstance(condition, (tuple, list)) or len(condition) != 2:
        raise ValueError("Separate-source conditioning requires exactly two tensors")
    a, b = condition
    _require_image(a, channels)
    _require_image(b, channels)
    if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
        raise ValueError("Source features must have matching shape/device/dtype")
    return a, b


class SymmetricSpatialChannelGate(nn.Module):
    """Shared directional spatial/channel scorer, fused with FP32 pair softmax.

    The spatial read sees query and both ordered outputs; global average/max
    descriptors give channel preferences. Swapping sources swaps the weights.
    These are relative preferences, not physical focus probabilities.
    """

    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.spatial = nn.Sequential(nn.Conv2d(3 * channels, hidden, 1), nn.SiLU(),
                                     nn.Conv2d(hidden, 1, 3, padding=1, bias=False))
        self.channel = nn.Sequential(nn.Conv2d(4 * channels, channels // 2, 1), nn.SiLU(),
                                     nn.Conv2d(channels // 2, channels, 1, bias=False))

    @staticmethod
    def _descriptor(x):
        return torch.cat((F.adaptive_avg_pool2d(x, 1), F.adaptive_max_pool2d(x, 1)), 1)

    def forward(self, query, a, b):
        sa = self.spatial(torch.cat((query, a, b), 1))
        sb = self.spatial(torch.cat((query, b, a), 1))
        da, db = self._descriptor(a), self._descriptor(b)
        ca = self.channel(torch.cat((da, db), 1))
        cb = self.channel(torch.cat((db, da), 1))
        with torch.autocast(device_type=a.device.type, enabled=False):
            logit = sa.float() - sb.float() + 0.5 * torch.tanh(ca.float() - cb.float())
            weights = torch.softmax(torch.stack((0.5 * logit, -0.5 * logit), 1), dim=1)
            result = weights[:, 0] * a.float() + weights[:, 1] * b.float()
        return result.to(dtype=a.dtype)


class DualSourceChannelCrossAttention(ChannelCrossAttention):
    """Two shared channel-attention reads, followed by symmetric local fusion."""

    def __init__(self, legacy):
        nn.Module.__init__(self)
        self.channels, self.heads, self.head_channels = legacy.channels, legacy.heads, legacy.head_channels
        self.q, self.k, self.v, self.output = legacy.q, legacy.k, legacy.v, legacy.output
        self.temperature_raw = legacy.temperature_raw
        self.source_gate = SymmetricSpatialChannelGate(self.channels)

    def prepare_kv(self, condition):
        a, b = _source_pair(condition, self.channels)
        return {"sources": (super().prepare_kv(a), super().prepare_kv(b)), "shape": tuple(a.shape)}

    def forward(self, query, condition=None, kv=None):
        _require_image(query, self.channels)
        if kv is None:
            kv = self.prepare_kv(condition)
        if tuple(query.shape) != tuple(kv["shape"]):
            raise ValueError("Separate-source channel query/cache shape mismatch")
        a = super().forward(query, kv=kv["sources"][0])
        b = super().forward(query, kv=kv["sources"][1])
        return self.source_gate(query, a, b)


class DualSourceWindowCrossAttention(WindowCrossAttention):
    """A 64-token query reads 128 source tokens in each aligned 8x8 window."""

    def __init__(self, legacy):
        nn.Module.__init__(self)
        self.channels, self.heads, self.head_channels = legacy.channels, legacy.heads, legacy.head_channels
        self.window_size = legacy.window_size
        self.query_norm, self.condition_norm = legacy.query_norm, legacy.condition_norm
        self.q, self.k, self.v, self.output = legacy.q, legacy.k, legacy.v, legacy.output
        self.relative_bias = legacy.relative_bias
        self.register_buffer("relative_index", legacy.relative_index, persistent=False)

    def prepare_kv(self, condition):
        a, b = _source_pair(condition, self.channels)
        ka, kb = super().prepare_kv(a), super().prepare_kv(b)
        return {"shape": tuple(a.shape), "key": torch.cat((ka["key"], kb["key"]), -2),
                "value": torch.cat((ka["value"], kb["value"]), -2),
                "valid_keys": torch.cat((ka["valid_keys"], kb["valid_keys"]), -1)}

    def forward(self, query, condition=None, kv=None):
        _require_image(query, self.channels)
        if kv is None:
            kv = self.prepare_kv(condition)
        _validate_kv(query, kv)
        batch, _, height, width = query.shape
        q = self._heads(self.q(self.query_norm(query)))
        length = self.window_size ** 2
        bias = self.relative_bias[self.relative_index.reshape(-1)].reshape(length, length, self.heads)
        bias = torch.cat((bias, bias), dim=1)
        with torch.autocast(device_type=query.device.type, enabled=False):
            logits = q.float() @ kv["key"].float().transpose(-2, -1) / math.sqrt(self.head_channels)
            logits = logits + bias.float().permute(2, 0, 1)[None]
            logits = logits.masked_fill(~kv["valid_keys"][:, None, None, :], float("-inf"))
            attended = logits.softmax(dim=-1) @ kv["value"].float()
        hp = math.ceil(height / self.window_size) * self.window_size
        wp = math.ceil(width / self.window_size) * self.window_size
        attended = attended.permute(0, 2, 1, 3).reshape(-1, length, self.channels)
        attended = (attended.reshape(batch, hp // self.window_size, wp // self.window_size,
                                    self.window_size, self.window_size, self.channels)
                    .permute(0, 5, 1, 3, 2, 4).reshape(batch, self.channels, hp, wp))
        return self.output(attended[:, :, :height, :width].to(dtype=kv["value"].dtype))
