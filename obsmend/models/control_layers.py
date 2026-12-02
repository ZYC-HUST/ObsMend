"""Source statistics and cross-attention layers for Appearance/Structure Control.

All source descriptors use only the two observations. Source encoders are shared
between A/B, while appearance/structure and different scales have separate
parameters. Conditions and optional K/V caches are explicit return values; no
autograd graph or image-specific cache is retained on a module.

The channel attention and gated depthwise FFN follow the operations described in
Restormer (Zamir et al., CVPR 2022), adapted here for cross-source conditioning.
The local mean/contrast/residual descriptors are a dense adaptation inspired by
SPD-MEF, not a reproduction of its patch-vector decomposition/fusion rules.
"""

import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


def _require_image(image, channels=None):
    if image.ndim != 4 or min(image.shape) < 1:
        raise ValueError("Expected a nonempty BCHW image tensor")
    if channels is not None and image.shape[1] != channels:
        raise ValueError(f"Expected {channels} image channels")
    if not image.is_floating_point():
        raise ValueError("Images must use a floating point dtype")


def _reflect_indices(size, before, after, device):
    """REFLECT_101 extended periodically, including pads larger than the image.

    A singleton dimension is extended constantly. This is the only meaningful
    continuation for that degenerate case and avoids an undefined period zero.
    """
    coordinates = torch.arange(-before, size + after, device=device)
    if size == 1:
        return torch.zeros_like(coordinates)
    period = 2 * (size - 1)
    folded = coordinates.remainder(period)
    return torch.minimum(folded, period - folded).long()


def reflect101_pad(image, padding):
    """Pad (left, right, top, bottom) without torch.reflect's size restriction."""
    left, right, top, bottom = padding
    if min(padding) < 0:
        raise ValueError("Reflection padding must be nonnegative")
    if left or right:
        image = image.index_select(-1, _reflect_indices(image.shape[-1], left, right, image.device))
    if top or bottom:
        image = image.index_select(-2, _reflect_indices(image.shape[-2], top, bottom, image.device))
    return image


def local_statistics(image01, k, eps=1 / 255):
    """Return FP32 (RGB mean, scalar contrast, RGB standardized residual).

    The variance is mathematically E[I**2]-E[I]**2. A per-image/channel reference
    is subtracted before averaging to reduce cancellation and make constant-image
    behavior exact, while preserving the same statistic and source gradients.
    """
    _require_image(image01, 3)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k % 2 != 1:
        raise ValueError("The statistics window must be a positive odd integer")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("The statistics epsilon must be finite and positive")
    with torch.autocast(device_type=image01.device.type, enabled=False):
        image = image01.float()
        reference = image[..., :1, :1]
        centered = image - reference
        radius = k // 2
        pad = (radius,) * 4
        mean_centered = F.avg_pool2d(reflect101_pad(centered, pad), k, stride=1)
        mean = mean_centered + reference
        square_mean = F.avg_pool2d(reflect101_pad(centered.square(), pad), k, stride=1)
        variance = (square_mean - mean_centered.square()).clamp_min(0)
        contrast = (variance.mean(dim=1, keepdim=True) + eps * eps).sqrt()
        residual = (image - mean) / contrast
    return mean, contrast, residual


def gaussian_blur_rgb(image01, sigma=16):
    """Fixed FP32 separable Gaussian with truncate=3 and REFLECT_101 borders."""
    _require_image(image01, 3)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian sigma must be finite and positive")
    with torch.autocast(device_type=image01.device.type, enabled=False):
        image = image01.float()
        radius = math.ceil(3 * sigma)
        position = torch.arange(-radius, radius + 1, device=image.device, dtype=torch.float32)
        kernel = torch.exp(-position.square() / (2 * sigma * sigma))
        kernel = kernel / kernel.sum()
        horizontal = kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1)
        vertical = kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1)
        image = F.conv2d(reflect101_pad(image, (radius, radius, 0, 0)), horizontal, groups=3)
        image = F.conv2d(reflect101_pad(image, (0, 0, radius, radius)), vertical, groups=3)
    return image


class LayerNorm2d(nn.Module):
    """Per-pixel channel LayerNorm with FP32 statistics and learned affine."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            values = x.float()
            variance, mean = torch.var_mean(values, dim=1, unbiased=False, keepdim=True)
            normalized = (values - mean) * torch.rsqrt(variance + self.eps)
            output = normalized * self.weight.float()[None, :, None, None]
            output = output + self.bias.float()[None, :, None, None]
        return output.to(dtype=x.dtype)


class _SourceScaleEncoder(nn.Module):
    def __init__(self, inputs, channels, scale):
        super().__init__()
        self.scale = scale
        self.lift = nn.Sequential(nn.Conv2d(inputs, 32, 3, padding=1), nn.SiLU())
        self.body = nn.Sequential(
            nn.Conv2d(32, channels // 2, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels // 2, channels // 2, 3, padding=1), nn.SiLU(),
        )

    def forward(self, descriptor):
        # Do not pool the signed descriptor before its nonlinear feature lift.
        return self.body(F.avg_pool2d(self.lift(descriptor), self.scale, self.scale))


class SourceObservationEncoder(nn.Module):
    """Encode symmetric source observations at scales 2/4.

    Input A/B are BCHW RGB in the model's fixed [-1,1] range. Output uses string
    scale keys and only contains enabled appearance/structure/rgb entries. The
    2B source batch shares every encoder weight; aggregation is mean + abs diff.
    """

    def __init__(self, scales=None, appearance=True, structure=True, rgb_bypass=True):
        super().__init__()
        if not (appearance or structure):
            raise ValueError("At least one observation branch must be enabled")
        if rgb_bypass and not appearance:
            raise ValueError("RGB bypass requires appearance conditioning")
        if scales is None:
            scales = {2: 256, 4: 384}
        if not isinstance(scales, Mapping) or not scales:
            raise ValueError("scales must be a nonempty scale-to-channel mapping")
        normalized = {int(scale): int(channels) for scale, channels in scales.items()}
        if len(normalized) != len(scales) or any(scale not in (2, 4) for scale in normalized):
            raise ValueError("Observation scales must be distinct and belong to {2,4}")
        if any(channels <= 0 or channels % 2 for channels in normalized.values()):
            raise ValueError("Observation channels must be positive even integers")
        self.scales = dict(sorted(normalized.items()))
        self.appearance = bool(appearance)
        self.structure = bool(structure)
        self.rgb_bypass = bool(rgb_bypass)
        self.epsilon = 1 / 255
        self.sigma = 16
        self.appearance_encoders = nn.ModuleDict({
            str(scale): _SourceScaleEncoder(6, channels, scale)
            for scale, channels in self.scales.items()
        } if self.appearance else {})
        self.structure_encoders = nn.ModuleDict({
            str(scale): _SourceScaleEncoder(4, channels, scale)
            for scale, channels in self.scales.items()
        } if self.structure else {})

    @staticmethod
    def _symmetric(encoded, batch):
        a, b = encoded.split(batch, dim=0)
        return torch.cat(((a + b) * 0.5, (a - b).abs()), dim=1)

    def forward(self, a, b):
        _require_image(a, 3)
        if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
            raise ValueError("Source A/B must have identical shapes, devices and dtypes")
        if min(a.shape[-2:]) < max(self.scales):
            raise ValueError("Sources are smaller than the requested observation scale")
        if any(length % scale for scale in self.scales for length in a.shape[-2:]):
            raise ValueError("Source spatial dimensions must be divisible by observation scales")
        batch = a.shape[0]
        with torch.autocast(device_type=a.device.type, enabled=False):
            sources01 = (torch.cat((a, b), dim=0).float() + 1) * 0.5
            low = gaussian_blur_rgb(sources01, self.sigma) if self.appearance else None
        observations = {}
        for scale in self.scales:
            key = str(scale)
            mean, contrast, residual = local_statistics(sources01, {2: 7, 4: 15}[scale], self.epsilon)
            condition = {}
            if self.appearance:
                descriptor = torch.cat((2 * mean - 1, 2 * low - 1), dim=1)
                condition["appearance"] = self._symmetric(self.appearance_encoders[key](descriptor), batch)
            if self.structure:
                descriptor = torch.cat((residual, contrast), dim=1)
                condition["structure"] = self._symmetric(self.structure_encoders[key](descriptor), batch)
            if self.rgb_bypass:
                low_a, low_b = low.split(batch, dim=0)
                condition["rgb"] = F.avg_pool2d(low_a + low_b - 1, scale, scale)
            observations[key] = condition
        return observations


def _projection(channels):
    return nn.Sequential(nn.Conv2d(channels, channels, 1),
                         nn.Conv2d(channels, channels, 3, padding=1, groups=channels))


def _attention_dimensions(channels, heads):
    if heads is None:
        heads = channels // 64
    if channels <= 0 or heads <= 0 or channels % heads:
        raise ValueError("Attention channels must be positive and divisible by the head count")
    return heads, channels // heads


def _validate_kv(query, kv):
    if tuple(query.shape) != tuple(kv["shape"]):
        raise ValueError("Cached condition shape does not match the current query")
    if kv["key"].device != query.device or kv["value"].device != query.device:
        raise ValueError("Cached K/V and query must be on the same device")


class ChannelCrossAttention(nn.Module):
    """Cross-attention with channel matching and unnormalized source Values."""

    def __init__(self, channels, heads=None):
        super().__init__()
        self.channels = channels
        self.heads, self.head_channels = _attention_dimensions(channels, heads)
        self.q, self.k, self.v = (_projection(channels) for _ in range(3))
        self.output = nn.Conv2d(channels, channels, 1)
        self.temperature_raw = nn.Parameter(torch.full((self.heads, 1, 1), math.log(math.expm1(1.0))))

    @property
    def temperature(self):
        return F.softplus(self.temperature_raw.float())

    def prepare_kv(self, condition):
        _require_image(condition, self.channels)
        batch, _, height, width = condition.shape
        key = self.k(condition).reshape(batch, self.heads, self.head_channels, height * width)
        value = self.v(condition).reshape(batch, self.heads, self.head_channels, height * width)
        with torch.autocast(device_type=condition.device.type, enabled=False):
            key = F.normalize(key.float(), dim=-1, eps=1e-6)
        return {"shape": tuple(condition.shape), "key": key, "value": value}

    def forward(self, query, condition=None, kv=None):
        _require_image(query, self.channels)
        if kv is None:
            if condition is None:
                raise ValueError("An explicit condition or prepared K/V is required")
            kv = self.prepare_kv(condition)
        _validate_kv(query, kv)
        batch, _, height, width = query.shape
        q = self.q(query).reshape(batch, self.heads, self.head_channels, height * width)
        with torch.autocast(device_type=query.device.type, enabled=False):
            q = F.normalize(q.float(), dim=-1, eps=1e-6)
            logits = (q @ kv["key"].float().transpose(-2, -1)) * self.temperature
            attended = logits.softmax(dim=-1) @ kv["value"].float()
        attended = attended.reshape(batch, self.channels, height, width).to(dtype=kv["value"].dtype)
        return self.output(attended)


def _partition_windows(image, window_size):
    """BCHW -> (B*n_windows, window_size**2, C), zero padding bottom/right."""
    batch, channels, height, width = image.shape
    hp = math.ceil(height / window_size) * window_size
    wp = math.ceil(width / window_size) * window_size
    image = F.pad(image, (0, wp - width, 0, hp - height))
    return (image.reshape(batch, channels, hp // window_size, window_size, wp // window_size, window_size)
            .permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, channels))


class WindowCrossAttention(nn.Module):
    """Aligned local spatial cross-attention with masked padded source keys."""

    def __init__(self, channels, window_size=8, heads=None):
        super().__init__()
        self.channels = channels
        self.heads, self.head_channels = _attention_dimensions(channels, heads)
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("Window size must be a positive integer")
        self.window_size = window_size
        self.query_norm, self.condition_norm = LayerNorm2d(channels), LayerNorm2d(channels)
        self.q, self.k, self.v = (_projection(channels) for _ in range(3))
        self.output = nn.Conv2d(channels, channels, 1)
        self.relative_bias = nn.Parameter(torch.zeros((2 * window_size - 1) ** 2, self.heads))
        grid = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij"))
        grid = grid.flatten(1)
        difference = (grid[:, :, None] - grid[:, None, :]).permute(1, 2, 0) + window_size - 1
        index = difference[..., 0] * (2 * window_size - 1) + difference[..., 1]
        self.register_buffer("relative_index", index.long(), persistent=False)

    def _heads(self, image):
        tokens = _partition_windows(image, self.window_size)
        return tokens.reshape(tokens.shape[0], tokens.shape[1], self.heads, self.head_channels).permute(0, 2, 1, 3)

    def prepare_kv(self, condition):
        _require_image(condition, self.channels)
        key = self._heads(self.k(self.condition_norm(condition)))
        value = self._heads(self.v(condition))
        batch, _, height, width = condition.shape
        valid = torch.ones((batch, 1, height, width), device=condition.device, dtype=torch.bool)
        valid = _partition_windows(valid, self.window_size).squeeze(-1)
        return {"shape": tuple(condition.shape), "key": key, "value": value, "valid_keys": valid}

    def forward(self, query, condition=None, kv=None):
        _require_image(query, self.channels)
        if kv is None:
            if condition is None:
                raise ValueError("An explicit condition or prepared K/V is required")
            kv = self.prepare_kv(condition)
        _validate_kv(query, kv)
        batch, _, height, width = query.shape
        q = self._heads(self.q(self.query_norm(query)))
        length = self.window_size ** 2
        bias = self.relative_bias[self.relative_index.reshape(-1)].reshape(length, length, self.heads)
        with torch.autocast(device_type=query.device.type, enabled=False):
            logits = q.float() @ kv["key"].float().transpose(-2, -1) / math.sqrt(self.head_channels)
            logits = logits + bias.float().permute(2, 0, 1)[None]
            logits = logits.masked_fill(~kv["valid_keys"][:, None, None, :], float("-inf"))
            # Every partial window has at least one real key; there are no fully
            # padded windows because the partition uses ceil(H/w), ceil(W/w).
            attended = logits.softmax(dim=-1) @ kv["value"].float()
        hp = math.ceil(height / self.window_size) * self.window_size
        wp = math.ceil(width / self.window_size) * self.window_size
        attended = attended.permute(0, 2, 1, 3).reshape(-1, length, self.channels)
        attended = (attended.reshape(batch, hp // self.window_size, wp // self.window_size,
                                    self.window_size, self.window_size, self.channels)
                    .permute(0, 5, 1, 3, 2, 4).reshape(batch, self.channels, hp, wp))
        attended = attended[:, :, :height, :width].to(dtype=kv["value"].dtype)
        return self.output(attended)


class GDFN(nn.Module):
    """Expansion-2 gated depthwise feed-forward transform (normalization external)."""

    def __init__(self, channels):
        super().__init__()
        self.project_in = nn.Conv2d(channels, 4 * channels, 1)
        self.depthwise = nn.Conv2d(4 * channels, 4 * channels, 3, padding=1, groups=4 * channels)
        self.project_out = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x):
        first, second = self.depthwise(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(first) * second)


def _zero_output(inputs, outputs):
    projection = nn.Conv2d(inputs, outputs, 1)
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    return projection


class ObservationControlBlock(nn.Module):
    """Read source conditions with current h/time and add two learned residuals."""

    def __init__(self, channels, tdim=512, structure_attention="window", appearance=True,
                 structure=True, rgb_bypass=True):
        super().__init__()
        if channels <= 0 or channels % 64:
            raise ValueError("Control width must be a positive multiple of 64")
        if structure_attention not in ("window", "channel"):
            raise ValueError("structure_attention must be 'window' or 'channel'")
        if not (appearance or structure):
            raise ValueError("At least one control branch must be enabled")
        if rgb_bypass and not appearance:
            raise ValueError("RGB bypass requires appearance conditioning")
        self.channels, self.tdim = channels, tdim
        self.appearance, self.structure, self.rgb_bypass = bool(appearance), bool(structure), bool(rgb_bypass)
        self.state_norm = nn.GroupNorm(32, channels)
        self.state_projection = nn.Conv2d(channels, channels, 1)
        self.time_projection = nn.Linear(tdim, channels)
        if self.appearance:
            self.appearance_attention = ChannelCrossAttention(channels)
            self.appearance_norm = LayerNorm2d(channels)
            self.appearance_ffn = GDFN(channels)
            self.appearance_out = _zero_output(channels, channels)
        if self.structure:
            attention = WindowCrossAttention if structure_attention == "window" else ChannelCrossAttention
            self.structure_attention = attention(channels)
            self.structure_norm = LayerNorm2d(channels)
            self.structure_ffn = GDFN(channels)
            self.structure_out = _zero_output(channels, channels)
        if self.rgb_bypass:
            self.rgb_out = _zero_output(3, channels)

    def prepare_kv(self, condition):
        cache = {}
        if self.appearance:
            cache["appearance"] = self.appearance_attention.prepare_kv(condition["appearance"])
        if self.structure:
            cache["structure"] = self.structure_attention.prepare_kv(condition["structure"])
        return cache

    def forward(self, h, temb, condition, kv=None):
        _require_image(h, self.channels)
        if temb.shape != (h.shape[0], self.tdim):
            raise ValueError("Time embedding shape does not match the control block")
        query = F.silu(self.state_projection(self.state_norm(h)) + self.time_projection(temb)[:, :, None, None])
        output = h
        for branch in ("appearance", "structure"):
            if not getattr(self, branch):
                continue
            attention = getattr(self, branch + "_attention")
            y = attention(query, condition=condition[branch], kv=None if kv is None else kv[branch])
            y = y + getattr(self, branch + "_ffn")(getattr(self, branch + "_norm")(y))
            output = output + getattr(self, branch + "_out")(y)
        if self.rgb_bypass:
            output = output + self.rgb_out(condition["rgb"])
        return output
