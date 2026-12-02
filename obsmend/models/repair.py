"""Reliability-Weighted Discrepancy Repair (RWDR).

The denoising forward still predicts epsilon. ``refine_rgb`` operates only on
floating RGB [0,1] observations and the pre-LF, min-max mapped sampled image.
It returns P + delta without clipping, normalization or LF calibration. The
caller applies the shared source-LF protocol exactly once after this module.

Mechanisms are informed by TTSR (separate matching/value features), MASA-SR
(reference/current differences), and MPRNet (high-resolution recovery). This
is an original task-specific implementation, not a port of their networks.
"""

from collections.abc import Mapping
import math

import torch
from torch import nn
from torch.nn import functional as F

from .control_base import ObservationControlledUNetV1, normalize_v1_options


def normalize_detail_options(options=None):
    defaults = dict(version=1, widths=[40, 80, 120], blocks=2,
                    match_channels=24, temperature=0.2, max_residual=0.5,
                    variant="reliable_difference", use_reliability=True,
                    use_matching=True, use_difference=True,
                    rgb_source_path=False, rgb_residual_limit=0.05)
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("detail options must be a mapping")
    if set(options) - set(defaults):
        raise ValueError(f"Unknown detail options: {sorted(set(options) - set(defaults))}")
    result = {**defaults, **dict(options)}
    if type(result["version"]) is not int or result["version"] != 1:
        raise ValueError("detail options version must be 1")
    widths = result["widths"]
    if (not isinstance(widths, (list, tuple)) or len(widths) != 3
            or any(type(c) is not int or c < 8 for c in widths)):
        raise ValueError("detail widths must contain three integers >= 8")
    result["widths"] = list(widths)
    for name in ("blocks", "match_channels"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"detail {name} must be a positive integer")
    for name in ("temperature", "max_residual", "rgb_residual_limit"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"detail {name} must be finite and positive")
        result[name] = float(value)
    if result["variant"] not in ("reliable_difference", "source_skip", "result_only"):
        raise ValueError("detail variant must be reliable_difference, source_skip or result_only")
    for name in ("use_reliability", "use_matching", "use_difference", "rgb_source_path"):
        if type(result[name]) is not bool:
            raise ValueError(f"detail {name} must be bool")
    if result["rgb_source_path"]:
        if result["variant"] != "reliable_difference":
            raise ValueError("rgb_source_path is only available in reliable_difference")
        if result["rgb_residual_limit"] > result["max_residual"]:
            raise ValueError("rgb_residual_limit must not exceed max_residual with rgb_source_path")
    # These switches describe implemented components rather than dormant ones.
    if result["variant"] != "reliable_difference":
        for name in ("use_reliability", "use_matching", "use_difference"):
            if name in options and options[name]:
                raise ValueError(f"{name} is only available in reliable_difference")
            result[name] = False
    return result


def normalize_v2_options(options=None):
    if options is None:
        options = {}
    if not isinstance(options, Mapping) or set(options) - {"backbone", "detail"}:
        raise ValueError("v2 model_options must contain only backbone and detail mappings")
    return dict(backbone=normalize_v1_options(options.get("backbone")),
                detail=normalize_detail_options(options.get("detail")))


class DetailResidualBlock(nn.Module):
    """Unnormalized feature residual: preserve source amplitude information."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + 0.1 * self.body(x)


class SharedDetailPyramid(nn.Module):
    def __init__(self, widths, blocks):
        super().__init__()
        self.stages = nn.ModuleList()
        previous = 3
        for scale, channels in enumerate(widths):
            self.stages.append(nn.Sequential(
                nn.Conv2d(previous, channels, 3, stride=1 if scale == 0 else 2, padding=1),
                nn.SiLU(), *[DetailResidualBlock(channels) for _ in range(blocks)]))
            previous = channels

    def forward(self, image):
        features = []
        for stage in self.stages:
            image = stage(image)
            features.append(image)
        return features


class AbsoluteSourceReliability(nn.Module):
    """Shared ordered scorer; two sigmoid outputs need not sum to one.

    It sees source observations, not the generated result, so matching to an
    already blurred prediction does not define the reliability target. Learned
    reliability is still an estimate, not a physical focus probability.
    """

    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 2)
        self.spatial = nn.Sequential(
            nn.Conv2d(3 * channels, hidden, 1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, 1, 1))
        self.channel = nn.Sequential(
            nn.Conv2d(4 * channels, channels, 1), nn.SiLU(), nn.Conv2d(channels, channels, 1))

    def forward(self, source, other):
        spatial = self.spatial(torch.cat([source, other, (source - other).abs()], 1))
        descriptor = torch.cat([F.adaptive_avg_pool2d(source, 1),
                                F.adaptive_max_pool2d(source, 1),
                                F.adaptive_avg_pool2d(other, 1),
                                F.adaptive_max_pool2d(other, 1)], 1)
        channel = self.channel(descriptor)
        return torch.sigmoid(spatial.float() + channel.float())


class ReliableDifferenceRead(nn.Module):
    """Same-coordinate two-source attention, followed by gated compensation.

    Q/K are normalized only for matching. V and the current feature use one
    shared, unnormalized projection so T - P is in the same feature basis.
    Relative reading weights and absolute confidence remain separate tensors.
    """

    def __init__(self, channels, options):
        super().__init__()
        self.options = options
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        if options["use_matching"]:
            self.match = nn.Conv2d(channels, options["match_channels"], 1, bias=False)
        if options["use_reliability"]:
            self.reliability = AbsoluteSourceReliability(channels)
        input_channels = channels * (3 if options["use_difference"] else 2)
        self.repair = nn.Sequential(nn.Conv2d(input_channels, channels, 1), nn.SiLU(),
                                    DetailResidualBlock(channels))
        self.gate = nn.Sequential(nn.Conv2d(3 * channels, channels, 1), nn.SiLU(),
                                  nn.Conv2d(channels, channels, 3, padding=1), nn.Sigmoid())

    def forward(self, a, b, p):
        va, vb, vp = self.value(a), self.value(b), self.value(p)
        if self.options["use_reliability"]:
            qa, qb = self.reliability(a, b), self.reliability(b, a)
        else:
            qa, qb = torch.ones_like(va, dtype=torch.float32), torch.ones_like(vb, dtype=torch.float32)
        if self.options["use_matching"]:
            query = F.normalize(self.match(p).float(), dim=1, eps=1e-6)
            ka = F.normalize(self.match(a).float(), dim=1, eps=1e-6)
            kb = F.normalize(self.match(b).float(), dim=1, eps=1e-6)
            ma = (query * ka).sum(1, keepdim=True) / self.options["temperature"]
            mb = (query * kb).sum(1, keepdim=True) / self.options["temperature"]
        else:
            ma, mb = torch.zeros_like(qa[:, :1]), torch.zeros_like(qb[:, :1])
        # FP32 avoids low precision underflow in confidence/log-softmax.
        weights = torch.softmax(torch.stack([ma + qa.clamp_min(1e-6).log(),
                                             mb + qb.clamp_min(1e-6).log()], 1), dim=1)
        confidence = weights[:, 0] * qa + weights[:, 1] * qb
        texture = (weights[:, 0] * va.float() + weights[:, 1] * vb.float()).to(vp.dtype)
        difference = texture - vp
        repair_inputs = [vp, texture]
        if self.options["use_difference"]:
            repair_inputs.append(difference)
        # Removing the explicit difference ablation also removes it from the gate.
        gate_context = difference if self.options["use_difference"] else texture
        gate = self.gate(torch.cat([vp, gate_context, confidence.to(vp.dtype)], 1))
        update = self.repair(torch.cat(repair_inputs, 1)) * gate * confidence.to(vp.dtype)
        return update, dict(reliability_a=qa, reliability_b=qb, weights=weights,
                            confidence=confidence, compensation_gate=gate,
                            difference=difference)


class SourceSkipRead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3 * channels, channels, 1), nn.SiLU(),
                                  DetailResidualBlock(channels))

    def forward(self, a, b, p):
        return self.body(torch.cat([p, (a + b) * 0.5, (a - b).abs()], 1))


class SourceDetailRecoveryHead(nn.Module):
    """Three-scale RGB residual head with a full-resolution recovery path."""

    def __init__(self, **options):
        super().__init__()
        self.options = normalize_detail_options(options)
        widths, blocks = self.options["widths"], self.options["blocks"]
        self.encoder = SharedDetailPyramid(widths, blocks)
        variant = self.options["variant"]
        if variant == "reliable_difference":
            self.readers = nn.ModuleList([ReliableDifferenceRead(c, self.options) for c in widths])
        elif variant == "source_skip":
            self.readers = nn.ModuleList([SourceSkipRead(c) for c in widths])
        else:
            self.readers = nn.ModuleList([nn.Sequential(*[DetailResidualBlock(c) for _ in range(2)])
                                          for c in widths])
        self.coarse = nn.Sequential(*[DetailResidualBlock(widths[-1]) for _ in range(blocks)])
        self.up = nn.ModuleList([nn.Conv2d(widths[i + 1], widths[i], 1) for i in range(2)])
        self.merge = nn.ModuleList([nn.Sequential(nn.Conv2d(2 * widths[i], widths[i], 3, padding=1),
                                                 nn.SiLU(),
                                                 *[DetailResidualBlock(widths[i]) for _ in range(blocks)])
                                   for i in range(2)])
        self.output = nn.Conv2d(widths[0], 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if self.options["rgb_source_path"]:
            # Created after every legacy layer, preserving their seeded weights.
            # A small positive sigmoid gate has a usable gradient at step zero;
            # this opt-in variant intentionally starts near, not at, identity.
            self.rgb_gate = nn.Conv2d(widths[0], 1, 3, padding=1)
            nn.init.zeros_(self.rgb_gate.weight)
            nn.init.constant_(self.rgb_gate.bias, -4.0)

    @staticmethod
    def _validate(a, b, p):
        if (a.ndim != 4 or a.shape[1] != 3 or a.shape != b.shape or a.shape != p.shape
                or a.device != b.device or a.device != p.device or a.dtype != b.dtype or a.dtype != p.dtype
                or not a.is_floating_point() or a.shape[0] < 1 or min(a.shape[-2:]) < 1):
            raise ValueError("detail inputs must be matching nonempty floating Bx3xHxW tensors")

    def forward(self, a, b, p, return_details=False):
        self._validate(a, b, p)
        variant = self.options["variant"]
        fp = self.encoder(p)
        if variant != "result_only":
            fa, fb = self.encoder(a), self.encoder(b)
        updates, diagnostics = [], []
        for index, reader in enumerate(self.readers):
            if variant == "reliable_difference":
                update, diagnostic = reader(fa[index], fb[index], fp[index])
                diagnostics.append(diagnostic)
            elif variant == "source_skip":
                update = reader(fa[index], fb[index], fp[index])
            else:
                update = reader(fp[index])
            updates.append(update)
        h = self.coarse(updates[2])
        for index in (1, 0):
            h = F.interpolate(self.up[index](h), size=updates[index].shape[-2:],
                              mode="bilinear", align_corners=False)
            h = self.merge[index](torch.cat([h, updates[index]], 1))
        rgb_details = None
        if self.options["rgb_source_path"]:
            # Feature-channel source preferences become one spatial A/B choice,
            # shared by all RGB channels. Reliability is already in these
            # weights; multiplying it into them again would count it twice.
            weights = diagnostics[0]["weights"].float().mean(2)
            source_rgb = weights[:, :1] * a.float() + weights[:, 1:2] * b.float()
            difference_rgb = source_rgb - p.float()
            source_gate = torch.sigmoid(self.rgb_gate(h).float())
            direct_residual = source_gate * difference_rgb
            learned_residual = self.options["rgb_residual_limit"] * torch.tanh(self.output(h).float())
            confidence = diagnostics[0]["confidence"].mean(1, keepdim=True)
            limit = self.options["max_residual"]
            delta = confidence * limit * torch.tanh((direct_residual + learned_residual) / limit)
            if return_details:
                rgb_details = dict(rgb_source_weights=weights, source_rgb=source_rgb,
                                   difference_rgb=difference_rgb, source_gate=source_gate,
                                   learned_residual=learned_residual, direct_residual=direct_residual)
        else:
            # Preserve the legacy arithmetic and state_dict exactly by default.
            delta = self.options["max_residual"] * torch.tanh(self.output(h).float())
            if variant == "reliable_difference":
                # Spatially varying gates can mix frequencies; LF correction remains
                # the caller's explicit final operation, not an implicit high-pass.
                # If both sources become unreliable, this is a true refusal path.
                delta = delta * diagnostics[0]["confidence"].mean(1, keepdim=True)
        corrected = p.float() + delta
        if not return_details:
            return corrected
        has_reliability = variant == "reliable_difference" and self.options["use_reliability"]
        result = dict(output=corrected, delta=delta, scales=diagnostics,
                      reliability_a=[d["reliability_a"] for d in diagnostics] if has_reliability else [],
                      reliability_b=[d["reliability_b"] for d in diagnostics] if has_reliability else [])
        if rgb_details is not None:
            result.update(rgb_details)
        return result


class DetailRecoveryUNetV2(ObservationControlledUNetV1):
    architecture = "detail_recovery_v2"

    def __init__(self, T=1000, ch=128, ch_mult=(1, 2, 3, 4), attn=(2,),
                 num_res_blocks=2, dropout=0.1, *, backbone=None, detail=None):
        options = normalize_v2_options(dict(backbone=backbone, detail=detail))
        super().__init__(T=T, ch=ch, ch_mult=ch_mult, attn=attn,
                         num_res_blocks=num_res_blocks, dropout=dropout, **options["backbone"])
        # V1's cached-condition checks require its original flat model_options.
        self.v2_options = options
        self._backbone_trainable = frozenset(name for name, p in self.named_parameters() if p.requires_grad)
        self.detail_head = SourceDetailRecoveryHead(**options["detail"])
        self.training_stage = None

    def set_training_stage(self, stage):
        """Set trainable partitions without changing .train()/.eval() flags.

        Backbone stage: train the original v1, freeze the identity detail head.
        Detail stage: freeze v1, train only its output head. Use model.eval()
        and model.detail_head.train() so frozen source/KV sampling is allowed.
        """
        if stage not in ("backbone", "detail"):
            raise ValueError("v2 training stage must be backbone or detail")
        for name, parameter in self.named_parameters():
            active = name.startswith("detail_head.") if stage == "detail" else name in self._backbone_trainable
            parameter.requires_grad_(active)
        self.training_stage = stage
        return self

    def refine_rgb(self, a, b, p, return_details=False):
        return self.detail_head(a, b, p, return_details=return_details)

    def forward(self, x, t=None, condition=None, *, mode="denoise", return_details=False):
        if mode == "refine":
            if condition is not None or t is not None:
                raise ValueError("RGB refinement does not accept a diffusion timestep or source cache")
            if x.ndim != 4 or x.shape[1] != 9:
                raise ValueError("refine x must be Bx9xHxW ordered as [A01,B01,P01]")
            return self.refine_rgb(x[:, :3], x[:, 3:6], x[:, 6:9], return_details)
        if mode != "denoise" or t is None or return_details:
            raise ValueError("denoise mode requires t and returns epsilon only")
        return super().forward(x, t, condition=condition)
