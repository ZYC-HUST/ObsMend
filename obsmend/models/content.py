"""Adaptive Content Aggregation (ACA).

Shared spatial and channel scores allocate complementary full-resolution source
features. See unet.py for the pinned upstream components and attribution.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .unet import ContentOnlyUNet


class MultiScaleSpatialChannelFusion(nn.Module):
    """Fuse full-resolution source features with spatial and channel scores.

For source features a/b of shape BxCxHxW::

    spatial = mean_s(up(g_s(u_a, u_b) - g_s(u_b, u_a)))
    channel = g_c(pool(a), pool(b)) - g_c(pool(b), pool(a))
    weight = sigmoid(spatial + channel_gain * tanh(channel))
    fused = weight * a + (1 - weight) * b

The reduction, context block, and spatial score head are shared across sources
and all scales. Final score projections have no bias, because a common output
bias would cancel in the directional subtraction. Diagnostic methods return
tensors explicitly; the module does not keep a persistent autograd cache.
"""

    def __init__(self, channels=128, spatial_width=32, context_width=64,
                 channel_width=256, channel_gain=0.5):
        super().__init__()
        if min(channels, spatial_width, context_width, channel_width) < 1:
            raise ValueError("channels and score widths must be positive")
        if not 0.0 <= channel_gain <= 1.0:
            raise ValueError("channel_gain must be between zero and one")
        self.channels = channels
        self.spatial_width = spatial_width
        self.context_width = context_width
        self.channel_width = channel_width
        self.channel_gain = float(channel_gain)
        self.scales = (1, 2, 4)

        self.reduce = nn.Sequential(
            nn.Conv2d(channels, spatial_width, 1, bias=True),
            nn.SiLU(),
        )
        self.context = nn.Sequential(
            nn.Conv2d(spatial_width, context_width, 3, padding=1, bias=True),
            nn.SiLU(),
            nn.Conv2d(context_width, spatial_width, 3, padding=1, bias=True),
            nn.SiLU(),
        )
        self.spatial_head = nn.Sequential(
            nn.Conv2d(2 * spatial_width, spatial_width, 1, bias=True),
            nn.SiLU(),
            nn.Conv2d(spatial_width, 1, 1, bias=False),
        )
        self.channel_head = nn.Sequential(
            nn.Conv2d(4 * channels, channel_width, 1, bias=True),
            nn.SiLU(),
            nn.Conv2d(channel_width, channels, 1, bias=False),
        )

    def _validate_sources(self, a, b):
        if a.ndim != 4 or a.shape != b.shape or a.shape[1] != self.channels:
            raise ValueError(
                f"source features must have identical Bx{self.channels}xHxW shapes")
        if min(a.shape[-2:]) < max(self.scales):
            raise ValueError("source feature height and width must be at least four")
        if a.device != b.device or a.dtype != b.dtype:
            raise ValueError("source features must share a device and dtype")

    @staticmethod
    def _descriptor(source):
        return torch.cat([
            F.adaptive_avg_pool2d(source, 1),
            F.adaptive_max_pool2d(source, 1),
        ], dim=1)

    def compute_scores(self, a, b):
        """Return raw spatial Bx1xHxW and channel BxCx1x1 score differences."""
        self._validate_sources(a, b)
        reduced_a, reduced_b = self.reduce(a), self.reduce(b)
        spatial = None
        target_size = a.shape[-2:]
        for scale in self.scales:
            source_a, source_b = reduced_a, reduced_b
            if scale != 1:
                source_a = F.avg_pool2d(source_a, kernel_size=scale, stride=scale)
                source_b = F.avg_pool2d(source_b, kernel_size=scale, stride=scale)
            context_a, context_b = self.context(source_a), self.context(source_b)
            score = (self.spatial_head(torch.cat([context_a, context_b], dim=1))
                     - self.spatial_head(torch.cat([context_b, context_a], dim=1)))
            if scale != 1:
                score = F.interpolate(score, size=target_size, mode="bilinear",
                                      align_corners=False)
            spatial = score if spatial is None else spatial + score
        spatial = spatial / len(self.scales)

        descriptor_a, descriptor_b = self._descriptor(a), self._descriptor(b)
        channel = (self.channel_head(torch.cat([descriptor_a, descriptor_b], dim=1))
                   - self.channel_head(torch.cat([descriptor_b, descriptor_a], dim=1)))
        return spatial, channel

    def fusion_weights(self, a, b):
        """Return BxCxHxW weights; swapping a/b complements these weights."""
        spatial, channel = self.compute_scores(a, b)
        return torch.sigmoid(spatial + self.channel_gain * torch.tanh(channel))

    def forward(self, a, b):
        weight = self.fusion_weights(a, b)
        return weight * a + (1.0 - weight) * b


class ContentOnlyUNetV01(ContentOnlyUNet):
    """The v0 denoiser with budget-matched spatial/channel content fusion.

    Initializing the unchanged v0 first preserves its retained-layer random
    initialization for an equal RNG seed. The temporary original APFM is then
    replaced, not retained or frozen. No checkpoint is loaded. The inference
    interface and the 64-channel cached content condition are unchanged.
    """

    architecture = "content_only_v01"

    def __init__(self, T=1000, ch=128, ch_mult=(1, 2, 3, 4), attn=(2,),
                 num_res_blocks=2, dropout=0.1):
        super().__init__(T=T, ch=ch, ch_mult=ch_mult, attn=attn,
                         num_res_blocks=num_res_blocks, dropout=dropout)
        self.content_encoder.fusion = MultiScaleSpatialChannelFusion(
            channels=128, spatial_width=32, context_width=64,
            channel_width=256, channel_gain=0.5)
