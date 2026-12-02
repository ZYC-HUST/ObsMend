"""Appearance/Structure Control at E2, E4, M8, D4, and D2."""

import math
from collections.abc import Mapping

import torch
from torch import nn

from .unet import ContentOnlyResBlock, DownSample, UpSample
from .control_base import ObservationControlledUNetV1, _autocast_signature
from .control_layers import ObservationControlBlock
from .dual_source import (
    SourceObservationEncoderV3, DualSourceChannelCrossAttention,
    DualSourceWindowCrossAttention,
)


V3_POINT_ORDER = ("E2", "E4", "M8", "D4", "D2")
V3_POINT_SCALES = {"E2": 2, "E4": 4, "M8": 8, "D4": 4, "D2": 2}
V3_SCALE_CHANNELS = {2: 256, 4: 384, 8: 512}


def normalize_v3_backbone_options(options=None, *, version=3):
    if version not in (3, 31):
        raise ValueError("V3 backbone version must be 3 or 31")
    mode = "aggregate" if version == 3 else "separate"
    defaults = dict(version=version, points=list(V3_POINT_ORDER), structure_attention="window",
                    appearance=True, structure=True, rgb_bypass=True,
                    source_residual_blocks=1, source_residual_scale=0.1,
                    statistics_windows={"2": 7, "4": 15, "8": 31}, source_mode=mode)
    if options is None:
        options = {}
    if not isinstance(options, Mapping) or set(options) - set(defaults):
        raise ValueError("Unknown or invalid V3 backbone options")
    result = {**defaults, **dict(options)}
    if type(result["version"]) is not int or result["version"] != version:
        raise ValueError(f"This architecture requires backbone version {version}")
    if result["source_mode"] != mode:
        raise ValueError(f"Backbone version {version} requires source_mode={mode}")
    points = result["points"]
    if (not isinstance(points, (tuple, list)) or not points
            or any(not isinstance(p, str) or p not in V3_POINT_ORDER for p in points)
            or len(points) != len(set(points))):
        raise ValueError(f"V3 points must be a distinct nonempty subset of {V3_POINT_ORDER}")
    result["points"] = [p for p in V3_POINT_ORDER if p in points]
    if result["structure_attention"] not in ("window", "channel"):
        raise ValueError("structure_attention must be window or channel")
    if version == 31 and result["structure_attention"] != "window":
        raise ValueError("V3.1 defines a spatial-window structure read")
    for name in ("appearance", "structure", "rgb_bypass"):
        if type(result[name]) is not bool:
            raise ValueError(f"{name} must be bool")
    if not (result["appearance"] or result["structure"]):
        raise ValueError("At least one observation branch is required")
    if result["rgb_bypass"] and not result["appearance"]:
        raise ValueError("RGB bypass requires appearance conditioning")
    if type(result["source_residual_blocks"]) is not int or result["source_residual_blocks"] < 0:
        raise ValueError("source_residual_blocks must be a nonnegative integer")
    scale = result["source_residual_scale"]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("source_residual_scale must be finite and positive")
    result["source_residual_scale"] = float(scale)
    windows = result["statistics_windows"]
    if not isinstance(windows, Mapping) or set(map(str, windows)) != {"2", "4", "8"} or len(windows) != 3:
        raise ValueError("statistics_windows must define scales 2, 4 and 8")
    windows = {str(k): v for k, v in windows.items()}
    if any(type(k) is not int or k < 1 or k % 2 != 1 for k in windows.values()):
        raise ValueError("Statistics window sizes must be positive odd integers")
    result["statistics_windows"] = {key: windows[key] for key in ("2", "4", "8")}
    return result


class ObservationControlledUNetV3(ObservationControlledUNetV1):
    architecture = "observation_control_v3"
    backbone_version = 3

    def __init__(self, T=1000, ch=128, ch_mult=(1, 2, 3, 4), attn=(2,),
                 num_res_blocks=2, dropout=0.1, *, _defer_extensions=False, **options):
        normalized = normalize_v3_backbone_options(options, version=self.backbone_version)
        # Preserve the seeded initialization order of shared modules.
        # Detail wrappers defer extensions until their common head also exists.
        super().__init__(T=T, ch=ch, ch_mult=ch_mult, attn=attn,
                         num_res_blocks=num_res_blocks, dropout=dropout,
                         points=("E4", "D4", "D2"),
                         structure_attention=normalized["structure_attention"],
                         appearance=normalized["appearance"], structure=normalized["structure"],
                         rgb_bypass=normalized["rgb_bypass"])
        self._v3_backbone_options = normalized
        if not _defer_extensions:
            self._initialize_v3_extensions()

    def _initialize_v3_extensions(self):
        if isinstance(self.observation_encoder, SourceObservationEncoderV3):
            raise RuntimeError("V3 extensions have already been initialized")
        options = self._v3_backbone_options
        scales = sorted({V3_POINT_SCALES[p] for p in options["points"]})
        self.observation_encoder = SourceObservationEncoderV3(
            self.observation_encoder, {s: V3_SCALE_CHANNELS[s] for s in scales},
            residual_blocks=options["source_residual_blocks"],
            residual_scale=options["source_residual_scale"],
            statistics_windows={int(k): v for k, v in options["statistics_windows"].items()},
            source_mode=options["source_mode"])
        for point in options["points"]:
            if point not in self.controls:
                self.controls[point] = ObservationControlBlock(
                    V3_SCALE_CHANNELS[V3_POINT_SCALES[point]], tdim=512,
                    structure_attention=options["structure_attention"],
                    appearance=options["appearance"], structure=options["structure"],
                    rgb_bypass=options["rgb_bypass"])
        for point in list(self.controls):
            if point not in options["points"]:
                del self.controls[point]
        # V3.1-only random modules are built after every V3 shared module.
        if options["source_mode"] == "separate":
            self.observation_encoder.initialize_separate_lifts()
            for control in self.controls.values():
                if control.appearance:
                    control.appearance_attention = DualSourceChannelCrossAttention(control.appearance_attention)
                if control.structure:
                    control.structure_attention = DualSourceWindowCrossAttention(control.structure_attention)
        self.model_options = options

    def encode_condition(self, a, b, cache_kv=False):
        if (a.ndim != 4 or a.shape[1] != 3 or a.shape != b.shape or a.device != b.device
                or a.dtype != b.dtype or not a.is_floating_point()):
            raise ValueError("V3 sources must be matching floating Bx3xHxW tensors")
        if a.shape[0] < 1 or any(s < self.spatial_divisor or s % self.spatial_divisor for s in a.shape[-2:]):
            raise ValueError("V3 source spatial dimensions must be positive multiples of eight")
        if type(cache_kv) is not bool or (cache_kv and self.training):
            raise ValueError("cache_kv must be bool and is evaluation-only")
        content = self.content_encoder(a, b)
        observations = self.observation_encoder(a, b)
        bundle = dict(content=content, observations=observations,
                      metadata=dict(owner=self._condition_owner, shape=tuple(a.shape), device=a.device,
                                    dtype=a.dtype, autocast_dtype=_autocast_signature(a.device.type),
                                    weight_versions=self._weight_versions()))
        if cache_kv:
            bundle["control_kv"] = {
                p: control.prepare_kv(observations[str(V3_POINT_SCALES[p])])
                for p, control in self.controls.items()}
        return bundle

    def _validate_condition(self, condition, x):
        if not isinstance(condition, Mapping):
            raise ValueError("V3 condition must be a bundle from encode_condition")
        meta = condition.get("metadata", {})
        if (meta.get("owner") is not self._condition_owner
                or meta.get("shape") != (x.shape[0], 3, *x.shape[-2:])
                or meta.get("device") != x.device or meta.get("dtype") != x.dtype):
            raise ValueError("V3 condition belongs to another model, source shape, device or dtype")
        if meta.get("autocast_dtype") != _autocast_signature(x.device.type):
            raise ValueError("V3 cached condition precision differs from denoising precision")
        if meta.get("weight_versions") != self._weight_versions():
            raise ValueError("V3 cached condition is stale after a model weight/device/dtype change")
        content = condition.get("content")
        if (not isinstance(content, torch.Tensor) or content.shape != (x.shape[0], 64, *x.shape[-2:])
                or content.device != x.device):
            raise ValueError("V3 content condition shape/device mismatch")
        observations = condition.get("observations")
        if not isinstance(observations, Mapping):
            raise ValueError("V3 source observation pyramid is missing")
        for scale in {V3_POINT_SCALES[p] for p in self.controls}:
            condition_scale = observations.get(str(scale))
            if not isinstance(condition_scale, Mapping):
                raise ValueError(f"Missing V3 observation scale {scale}")
            for key, enabled in (("appearance", self.model_options["appearance"]),
                                 ("structure", self.model_options["structure"]),
                                 ("rgb", self.model_options["rgb_bypass"])):
                if not enabled:
                    continue
                value = condition_scale.get(key)
                separate = self.model_options["source_mode"] == "separate" and key != "rgb"
                if separate:
                    if not isinstance(value, (tuple, list)) or len(value) != 2:
                        raise ValueError("V3.1 observation must contain two separate source features")
                    tensors = value
                else:
                    tensors = (value,)
                channels = 3 if key == "rgb" else V3_SCALE_CHANNELS[scale]
                expected = (x.shape[0], channels, x.shape[-2] // scale, x.shape[-1] // scale)
                if any(not isinstance(v, torch.Tensor) or tuple(v.shape) != expected
                       or v.device != x.device for v in tensors):
                    raise ValueError(f"V3 {key} scale {scale} shape/device mismatch")
        cached = condition.get("control_kv")
        if cached is not None and (not isinstance(cached, Mapping) or set(cached) != set(self.controls)):
            raise ValueError("V3 cached control K/V point set mismatch")

    def _apply_control(self, point, h, temb, condition):
        if point not in self.controls:
            return h
        observations = condition["observations"][str(V3_POINT_SCALES[point])]
        kv = condition.get("control_kv", {}).get(point)
        return self.controls[point](h, temb, observations, kv=kv)

    def forward(self, x, t, condition=None):
        if x.ndim != 4 or x.shape[1] != 9 or not x.is_floating_point():
            raise ValueError("V3 x must be floating Bx9xHxW ordered [A,B,x_t]")
        if x.shape[0] < 1 or any(s < self.spatial_divisor or s % self.spatial_divisor for s in x.shape[-2:]):
            raise ValueError("V3 input spatial dimensions must be positive multiples of eight")
        if t.ndim != 1 or t.shape[0] != x.shape[0] or t.device != x.device:
            raise ValueError("V3 t must contain one device-matched timestep per item")
        if condition is not None and self.training:
            raise ValueError("Training must encode sources internally")
        if condition is None:
            condition = self.encode_condition(x[:, :3], x[:, 3:6])
        else:
            self._validate_condition(condition, x)
        temb = self.time_embedding(t)
        h = self.head(torch.cat((condition["content"], self.proj_in(x[:, 6:])), 1))
        skips = [h]
        stage, block = 0, 0
        for layer in self.downblocks:
            if isinstance(layer, ContentOnlyResBlock):
                h = layer(h, temb)
                block += 1
                if block == self.num_res_blocks:
                    h = self._apply_control(f"E{2 ** stage}", h, temb, condition)
            elif isinstance(layer, DownSample):
                h = layer(h, temb, None, None)
                stage, block = stage + 1, 0
            else:
                raise RuntimeError(f"Unexpected encoder layer {type(layer).__name__}")
            skips.append(h)
        for layer in self.middleblocks:
            h = layer(h, temb)
        h = self._apply_control("M8", h, temb, condition)
        stage, block = self.num_stages - 1, 0
        for layer in self.upblocks:
            if isinstance(layer, ContentOnlyResBlock):
                h = layer(torch.cat((h, skips.pop()), 1), temb)
                block += 1
                if block == self.num_res_blocks + 1:
                    h = self._apply_control(f"D{2 ** stage}", h, temb, condition)
            elif isinstance(layer, UpSample):
                h = layer(h, temb, None, None)
                stage, block = stage - 1, 0
            else:
                raise RuntimeError(f"Unexpected decoder layer {type(layer).__name__}")
        assert not skips
        return self.tail(h)


class ObservationControlledUNetV31(ObservationControlledUNetV3):
    architecture = "observation_control_v31"
    backbone_version = 31
