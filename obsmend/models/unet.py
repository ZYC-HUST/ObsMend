"""Mask-DiFuser content-only ablation (v0).

Adapted from ``Diffusion/model.py`` in Linfeng-Tang/Mask-DiFuser, pinned at
9574766fe0ed96c2b8be3b1a63e6998c0a08b768. The original authors retain rights
to their code. Unchanged content, time, self-attention, and resampling modules
are imported from that submodule; it is not modified by this implementation.

The semantic encoder, all spatial cross-attention, and its three-way fusion
convolutions are absent. This is an architecture ablation, not an approximation
that feeds zeros to the semantic branch or leaves unused semantic parameters.
All learned fusion/denoising weights are initialized from scratch. The imported
TimeEmbedding creates its fixed sinusoidal table locally.
"""

from pathlib import Path
import sys

import torch
from torch import nn


_UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "Mask-DiFuser"
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from Diffusion.model import (  # noqa: E402
    AttnBlock,
    ContentEncoder,
    DownSample,
    Swish,
    TimeEmbedding,
    UpSample,
)


class ContentOnlyResBlock(nn.Module):
    """The original ResBlock through self-attention, without semantic injection."""

    def __init__(self, in_ch, out_ch, tdim, dropout, attn=False):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_ch),
            Swish(),
            nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1),
        )
        self.temb_proj = nn.Sequential(
            Swish(),
            nn.Linear(tdim, out_ch),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_ch),
            Swish(),
            nn.Dropout(dropout),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1),
        )
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0)
            if in_ch != out_ch else nn.Identity()
        )
        self.attn = AttnBlock(out_ch) if attn else nn.Identity()

    def forward(self, x, temb):
        h = self.block1(x)
        h = h + self.temb_proj(temb)[:, :, None, None]
        h = self.block2(h)
        h = h + self.shortcut(x)
        return self.attn(h)


class ContentOnlyUNet(nn.Module):
    """Predict epsilon from [source A, source B, x_t] with content conditioning.

    ``forward(x, t)`` encodes the sources on every training call so gradients
    reach ContentEncoder/APFM. In evaluation, callers may compute
    ``content = encode_condition(a, b)`` once per image pair and pass it to
    every ``forward(x, t, content=content)`` in the sampling loop. Caches belong
    to the same image pair, device, and model weights as the current call.

    The constructor never loads any checkpoint. There is deliberately no
    ``encoder`` attribute or semantic-cache argument. Sampling code must use
    the content-only interface rather than call the upstream semantic encoder.
    """

    architecture = "content_only_v0"

    def __init__(self, T=1000, ch=128, ch_mult=(1, 2, 3, 4), attn=(2,),
                 num_res_blocks=2, dropout=0.1):
        super().__init__()
        if not ch_mult:
            raise ValueError("ch_mult must contain at least one scale")
        if any(i < 0 or i >= len(ch_mult) for i in attn):
            raise ValueError("attention scale index is outside ch_mult")
        if num_res_blocks < 1:
            raise ValueError("num_res_blocks must be positive")
        self.spatial_divisor = 2 ** (len(ch_mult) - 1)
        tdim = ch * 4
        self.time_embedding = TimeEmbedding(T, ch, tdim)
        self.content_encoder = ContentEncoder(in_dim=3, embed_dim=128, out_dim=64)
        self.proj_in = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.GroupNorm(32, 64),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(128, ch, 3, stride=1, padding=1)

        self.downblocks = nn.ModuleList()
        skip_channels = [ch]
        now_ch = ch
        for i, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                self.downblocks.append(ContentOnlyResBlock(
                    now_ch, out_ch, tdim, dropout, attn=(i in attn)))
                now_ch = out_ch
                skip_channels.append(now_ch)
            if i != len(ch_mult) - 1:
                self.downblocks.append(DownSample(now_ch))
                skip_channels.append(now_ch)

        self.middleblocks = nn.ModuleList([
            ContentOnlyResBlock(now_ch, now_ch, tdim, dropout, attn=True),
            ContentOnlyResBlock(now_ch, now_ch, tdim, dropout, attn=False),
        ])

        self.upblocks = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = ch * mult
            for _ in range(num_res_blocks + 1):
                self.upblocks.append(ContentOnlyResBlock(
                    skip_channels.pop() + now_ch, out_ch, tdim, dropout,
                    attn=(i in attn)))
                now_ch = out_ch
            if i != 0:
                self.upblocks.append(UpSample(now_ch))
        assert not skip_channels

        self.tail = nn.Sequential(
            nn.GroupNorm(32, now_ch),
            Swish(),
            nn.Conv2d(now_ch, 3, 3, stride=1, padding=1),
        )

    def encode_condition(self, a, b):
        """Return the original 64-channel full-resolution content condition."""
        if a.ndim != 4 or a.shape[1] != 3 or a.shape != b.shape:
            raise ValueError("source A and B must have identical Bx3xHxW shapes")
        return self.content_encoder(a, b)

    def forward(self, x, t, content=None):
        if x.ndim != 4 or x.shape[1] != 9:
            raise ValueError("x must be Bx9xHxW, concatenated as [A, B, x_t]")
        if any(size % self.spatial_divisor for size in x.shape[-2:]):
            raise ValueError(
                f"height and width must be divisible by {self.spatial_divisor}; "
                "pad source images before sampling")
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("t must contain one time index per batch item")
        if content is None:
            content = self.encode_condition(x[:, :3], x[:, 3:6])
        expected_shape = (x.shape[0], 64, *x.shape[-2:])
        if tuple(content.shape) != expected_shape:
            raise ValueError(f"content must have shape {expected_shape}")

        x_in = torch.cat([content, self.proj_in(x[:, 6:])], dim=1)
        temb = self.time_embedding(t)
        h = self.head(x_in)
        skips = [h]
        for layer in self.downblocks:
            if isinstance(layer, ContentOnlyResBlock):
                h = layer(h, temb)
            else:
                # Unchanged upstream resamplers accept unused condition slots.
                h = layer(h, temb, None, None)
            skips.append(h)
        for layer in self.middleblocks:
            h = layer(h, temb)
        for layer in self.upblocks:
            if isinstance(layer, ContentOnlyResBlock):
                h = layer(torch.cat([h, skips.pop()], dim=1), temb)
            else:
                h = layer(h, temb, None, None)
        assert not skips
        return self.tail(h)
