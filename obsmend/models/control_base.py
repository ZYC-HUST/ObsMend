"""Source-statistics and cross-attention controls on the v0.1 denoiser.

The original v0.1 layers are constructed first, preserving their initialization
under an equal RNG seed. Controls are attached at explicit encoder/decoder stage
boundaries. No checkpoint is loaded and no upstream source is modified.
"""

from collections.abc import Mapping

import torch
from torch import nn

from .unet import ContentOnlyResBlock, DownSample, UpSample
from .content import ContentOnlyUNetV01
from .control_layers import SourceObservationEncoder, ObservationControlBlock


V1_OPTIONS_VERSION = 1
POINT_ORDER = ("E2", "E4", "D4", "D2")
POINT_SCALES = {"E2": 2, "E4": 4, "D4": 4, "D2": 2}
SCALE_CHANNELS = {2: 256, 4: 384}


def _autocast_signature(device_type):
    """Torch 2.2-compatible precision identity for reusable source caches."""
    if device_type == "cpu":
        return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None
    if device_type == "cuda":
        return torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None
    return None


def normalize_v1_options(options=None):
    """Return a complete JSON-safe architecture identity; reject unknown fields.

    Point order is canonical: it describes enabled sites, not execution order.
    Missing fields select the documented main candidate. Store this dictionary
    in checkpoints and compare it before resuming training.
    """
    defaults = dict(version=V1_OPTIONS_VERSION, points=["E4", "D4", "D2"],
                    structure_attention="window", appearance=True,
                    structure=True, rgb_bypass=True)
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("v1 model_options must be a mapping")
    unknown = set(options) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown v1 model_options: {sorted(unknown)}")
    result = {**defaults, **dict(options)}
    if type(result["version"]) is not int or result["version"] != V1_OPTIONS_VERSION:
        raise ValueError(f"v1 model_options version must be {V1_OPTIONS_VERSION}")
    points = result["points"]
    if (not isinstance(points, (list, tuple)) or not points
            or any(not isinstance(point, str) or point not in POINT_ORDER for point in points)
            or len(set(points)) != len(points)):
        raise ValueError(f"v1 points must be a nonempty distinct subset of {POINT_ORDER}")
    result["points"] = [point for point in POINT_ORDER if point in points]
    if result["structure_attention"] not in ("window", "channel"):
        raise ValueError("v1 structure_attention must be 'window' or 'channel'")
    for field in ("appearance", "structure", "rgb_bypass"):
        if type(result[field]) is not bool:
            raise ValueError(f"v1 {field} must be a bool")
    if not (result["appearance"] or result["structure"]):
        raise ValueError("v1 requires at least one observation control branch")
    if result["rgb_bypass"] and not result["appearance"]:
        raise ValueError("v1 rgb_bypass requires appearance=True")
    return result


class ObservationControlledUNetV1(ContentOnlyUNetV01):
    """Predict epsilon with symmetric source conditions and stage-level controls.

    ``encode_condition(a, b, cache_kv=True)`` is an evaluation-only optimization.
    It returns an explicit bundle; neither features nor autograd graphs are kept
    on the model. Cached conditions belong to the same source pair, device,
    model instance and weights. Metadata rejects shape/device/weight mismatches;
    callers remain responsible for not reusing a bundle for another same-shaped
    image pair. Training always builds conditions internally for each forward.
    """

    architecture = "observation_control_v1"

    def __init__(self, T=1000, ch=128, ch_mult=(1, 2, 3, 4), attn=(2,),
                 num_res_blocks=2, dropout=0.1, *, points=("E4", "D4", "D2"),
                 structure_attention="window", appearance=True, structure=True,
                 rgb_bypass=True, version=V1_OPTIONS_VERSION):
        options = normalize_v1_options(dict(
            version=version, points=points, structure_attention=structure_attention,
            appearance=appearance, structure=structure, rgb_bypass=rgb_bypass))
        if (T != 1000 or ch != 128 or tuple(ch_mult) != (1, 2, 3, 4)
                or tuple(attn) != (2,) or num_res_blocks != 2):
            raise ValueError("v1 uses the fixed T1000/ch128/mult(1,2,3,4)/attn(2)/res2 backbone")
        super().__init__(T=T, ch=ch, ch_mult=ch_mult, attn=attn,
                         num_res_blocks=num_res_blocks, dropout=dropout)
        self.model_options = options
        self.num_res_blocks = num_res_blocks
        self.num_stages = len(ch_mult)
        self._condition_owner = object()
        scales = sorted({POINT_SCALES[point] for point in options["points"]})
        self.observation_encoder = SourceObservationEncoder(
            scales={scale: SCALE_CHANNELS[scale] for scale in scales},
            appearance=appearance, structure=structure, rgb_bypass=rgb_bypass)
        self.controls = nn.ModuleDict({point: ObservationControlBlock(
            SCALE_CHANNELS[POINT_SCALES[point]], tdim=ch * 4,
            structure_attention=structure_attention, appearance=appearance,
            structure=structure, rgb_bypass=rgb_bypass) for point in options["points"]})

    def _weight_versions(self):
        # _version advances on standard in-place optimizer/load_state_dict writes.
        # This avoids hashing/copying GPU tensors at each denoising step.
        return tuple((parameter._version, parameter.device, parameter.dtype)
                     for parameter in self.parameters())

    def encode_condition(self, a, b, cache_kv=False):
        if (a.ndim != 4 or a.shape[1] != 3 or a.shape != b.shape
                or a.device != b.device or a.dtype != b.dtype
                or not a.is_floating_point()):
            raise ValueError("v1 sources must be identical-shape/device/dtype floating Bx3xHxW tensors")
        if a.shape[0] < 1 or any(size < self.spatial_divisor or size % self.spatial_divisor
                               for size in a.shape[-2:]):
            raise ValueError("v1 source height/width must be positive multiples of eight")
        if type(cache_kv) is not bool:
            raise ValueError("cache_kv must be bool")
        if cache_kv and self.training:
            raise ValueError("v1 KV caching is evaluation-only")
        content = self.content_encoder(a, b)
        observations = self.observation_encoder(a, b)
        bundle = dict(content=content, observations=observations,
                      metadata=dict(owner=self._condition_owner, shape=tuple(a.shape),
                                    device=a.device, dtype=a.dtype,
                                    autocast_dtype=_autocast_signature(a.device.type),
                                    weight_versions=self._weight_versions()))
        if cache_kv:
            bundle["control_kv"] = {
                point: control.prepare_kv(observations[str(POINT_SCALES[point])])
                for point, control in self.controls.items()}
        return bundle

    def _validate_condition(self, condition, x):
        if not isinstance(condition, Mapping):
            raise ValueError("v1 condition must be a bundle from encode_condition")
        metadata = condition.get("metadata", {})
        expected_shape = (x.shape[0], 3, *x.shape[-2:])
        if (metadata.get("owner") is not self._condition_owner
                or metadata.get("shape") != expected_shape
                or metadata.get("device") != x.device or metadata.get("dtype") != x.dtype):
            raise ValueError("v1 condition belongs to a different model, shape, device or source dtype")
        if metadata.get("autocast_dtype") != _autocast_signature(x.device.type):
            raise ValueError("v1 condition was encoded under a different autocast precision")
        if metadata.get("weight_versions") != self._weight_versions():
            raise ValueError("v1 condition is stale after a model weight/device/dtype change")
        content = condition.get("content")
        if (not isinstance(content, torch.Tensor)
                or tuple(content.shape) != (x.shape[0], 64, *x.shape[-2:])
                or content.device != x.device):
            raise ValueError("v1 cached content shape/device mismatch")
        observations = condition.get("observations")
        if not isinstance(observations, Mapping):
            raise ValueError("v1 condition is missing observation pyramids")
        scales = {POINT_SCALES[point] for point in self.controls}
        for scale in scales:
            source = observations.get(str(scale))
            if not isinstance(source, Mapping):
                raise ValueError(f"v1 condition is missing scale {scale}")
            keys = [key for key, enabled in (("appearance", self.model_options["appearance"]),
                    ("structure", self.model_options["structure"]),
                    ("rgb", self.model_options["rgb_bypass"])) if enabled]
            for key in keys:
                tensor = source.get(key)
                channels = 3 if key == "rgb" else SCALE_CHANNELS[scale]
                shape = (x.shape[0], channels, x.shape[-2] // scale, x.shape[-1] // scale)
                if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or tensor.device != x.device:
                    raise ValueError(f"v1 cached {key} scale {scale} shape/device mismatch")
        cached = condition.get("control_kv")
        if cached is not None and (not isinstance(cached, Mapping) or set(cached) != set(self.controls)):
            raise ValueError("v1 cached KV point set mismatch")

    def _apply_control(self, point, h, temb, condition):
        if point not in self.controls:
            return h
        observations = condition["observations"][str(POINT_SCALES[point])]
        kv = condition.get("control_kv", {}).get(point)
        return self.controls[point](h, temb, observations, kv=kv)

    def forward(self, x, t, condition=None):
        if x.ndim != 4 or x.shape[1] != 9 or not x.is_floating_point():
            raise ValueError("v1 x must be floating Bx9xHxW ordered as [A,B,x_t]")
        if x.shape[0] < 1 or any(size < self.spatial_divisor or size % self.spatial_divisor
                               for size in x.shape[-2:]):
            raise ValueError("v1 input height/width must be positive multiples of eight")
        if t.ndim != 1 or t.shape[0] != x.shape[0] or t.device != x.device:
            raise ValueError("v1 t must contain one device-matched time index per batch item")
        if condition is not None and self.training:
            raise ValueError("v1 training must encode sources internally; external cached conditions are forbidden")
        if condition is None:
            condition = self.encode_condition(x[:, :3], x[:, 3:6])
        else:
            self._validate_condition(condition, x)

        x_in = torch.cat([condition["content"], self.proj_in(x[:, 6:])], dim=1)
        temb = self.time_embedding(t)
        h = self.head(x_in)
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
                raise RuntimeError(f"Unexpected v1 encoder layer: {type(layer).__name__}")
            # In particular E4 modifies this skip, not earlier skips at H/4.
            skips.append(h)
        for layer in self.middleblocks:
            h = layer(h, temb)
        stage, block = self.num_stages - 1, 0
        for layer in self.upblocks:
            if isinstance(layer, ContentOnlyResBlock):
                h = layer(torch.cat([h, skips.pop()], dim=1), temb)
                block += 1
                if block == self.num_res_blocks + 1:
                    h = self._apply_control(f"D{2 ** stage}", h, temb, condition)
            elif isinstance(layer, UpSample):
                h = layer(h, temb, None, None)
                stage, block = stage - 1, 0
            else:
                raise RuntimeError(f"Unexpected v1 decoder layer: {type(layer).__name__}")
        assert not skips
        return self.tail(h)
