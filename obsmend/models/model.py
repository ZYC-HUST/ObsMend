"""ObsMend combines the controlled denoiser with reliable detail repair.

The head emits P + delta. Final source low-frequency calibration is applied
once by the inference pipeline. Construction does not load pretrained weights.
"""

from collections.abc import Mapping

from .repair import SourceDetailRecoveryHead, normalize_detail_options
from .control import ObservationControlledUNetV3, normalize_v3_backbone_options


def _normalize_options(options, version):
    if options is None:
        options = {}
    if not isinstance(options, Mapping) or set(options) - {"backbone", "detail"}:
        raise ValueError("V3 model_options must contain only backbone and detail")
    detail = options.get("detail")
    if detail is None:
        detail = {}
    if not isinstance(detail, Mapping):
        raise ValueError("V3 detail options must be a mapping")
    # Defaults select the final V2 RGB source-path architecture; users can still
    # explicitly configure a supported head variant for controlled ablations.
    detail = normalize_detail_options({"rgb_source_path": True, "rgb_residual_limit": 0.05, **detail})
    return dict(backbone=normalize_v3_backbone_options(options.get("backbone"), version=version),
                detail=detail)


def normalize_v3_options(options=None):
    return _normalize_options(options, version=3)


def normalize_v31_options(options=None):
    return _normalize_options(options, version=31)


class DetailRecoveryUNetV3(ObservationControlledUNetV3):
    architecture = "detail_recovery_v3"
    backbone_version = 3

    def __init__(self, T=1000, ch=128, ch_mult=(1, 2, 3, 4), attn=(2,),
                 num_res_blocks=2, dropout=0.1, *, backbone=None, detail=None):
        options = _normalize_options(dict(backbone=backbone, detail=detail), self.backbone_version)
        super().__init__(T=T, ch=ch, ch_mult=ch_mult, attn=attn,
                         num_res_blocks=num_res_blocks, dropout=dropout,
                         _defer_extensions=True, **options["backbone"])
        # Initialize the shared backbone and repair head before extension
        # layers to preserve the seeded initialization order.
        self.detail_head = SourceDetailRecoveryHead(**options["detail"])
        self._initialize_v3_extensions()
        self.v3_options = options
        # Existing staged-training/caching tools use this interface name.
        self.v2_options = options
        self._backbone_trainable = frozenset(
            name for name, parameter in self.named_parameters()
            if parameter.requires_grad and not name.startswith("detail_head."))
        self.training_stage = None

    def set_training_stage(self, stage):
        if stage not in ("backbone", "detail"):
            raise ValueError("V3 training stage must be backbone or detail")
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
                raise ValueError("RGB refinement does not accept timestep or source cache")
            if x.ndim != 4 or x.shape[1] != 9:
                raise ValueError("refine x must be Bx9xHxW ordered [A01,B01,P01]")
            return self.refine_rgb(x[:, :3], x[:, 3:6], x[:, 6:9], return_details)
        if mode != "denoise" or t is None or return_details:
            raise ValueError("denoise mode requires t and returns epsilon only")
        return super().forward(x, t, condition=condition)


class DetailRecoveryUNetV31(DetailRecoveryUNetV3):
    architecture = "detail_recovery_v31"
    backbone_version = 31
