"""Paper metrics and the extended IVIF_ZOO evaluation protocol."""
from __future__ import annotations

from importlib.metadata import version
import math
import warnings

import numpy as np
from PIL import Image
import torch

from .qy import YangQy
from .reference import load_reference

PAPER_METRICS = {
    "Lytro": ("MI", "Qcb", "Qabf", "Qy", "VIF", "PI"),
    "MFFW": ("MI", "Qcb", "Qabf", "Qy", "VIF", "PI"),
    "MFI-WHU": ("MI", "Qcb", "Qabf", "PSNR_GT_RGB", "SSIM_GT_RGB", "LPIPS_ALEX_GT_RGB"),
    "RealMFF": ("MI", "Qcb", "Qabf", "PSNR_GT_RGB", "SSIM_GT_RGB", "LPIPS_ALEX_GT_RGB"),
}
IVIF_METRICS = ("CE", "NMI", "QNCIE", "TE", "EI", "Qy", "Qcb", "EN", "MI",
                "SF", "AG", "SD", "CC", "SCD", "VIF", "MSE_SRC", "PSNR_SRC",
                "Qabf", "Nabf", "SSIM_SRC", "MS_SSIM_SRC")
GT_METRICS = tuple(f"{name}_GT_{space}" for space in ("Y", "RGB") for name in
                   ("MSE", "PSNR", "SSIM", "MS_SSIM", "LPIPS_ALEX", "LPIPS_VGG"))
ALL_METRICS = IVIF_METRICS + ("PI",) + GT_METRICS


def read_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")), np.asarray(image.convert("RGB"))


def perceptual_tensor(image, device):
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).to(
        device=device, dtype=torch.float32).unsqueeze(0)


class MetricEngine:
    """CPU statistical metrics; --device controls LPIPS only.

    PI always uses CPU to preserve the published protocol. No input is resized,
    aligned, normalized per image, or cropped except for PI's four-pixel border.
    """
    def __init__(self, *, device="cpu", reference_dir=None, offline=False):
        self.reference = load_reference(reference_dir, offline=offline)
        self.qy = YangQy("cpu")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self._pi = None
        self._lpips = {}

    def pi(self, rgb):
        if self._pi is None:
            if version("pyiqa") != "0.1.13":
                raise RuntimeError("The paper PI protocol requires pyiqa==0.1.13")
            from .pi_acceleration import install_exact_pi_acceleration
            install_exact_pi_acceleration()
            import pyiqa
            self._pi = pyiqa.create_metric("pi", device="cpu", crop_border=4,
                                          color_space="ycbcr").eval()
        return self._pi(perceptual_tensor(rgb, "cpu") / 255.0).item()

    def lpips(self, pred, target, net):
        if net not in self._lpips:
            import lpips
            model = lpips.LPIPS(net=net, version="0.1", verbose=False).to(self.device).eval()
            model.requires_grad_(False)
            self._lpips[net] = model
        return self._lpips[net](perceptual_tensor(pred, self.device) / 127.5 - 1,
                               perceptual_tensor(target, self.device) / 127.5 - 1).item()

    @torch.inference_mode()
    def evaluate(self, source_a, source_b, prediction, target=None, *, metrics):
        images = [read_image(path) for path in (source_a, source_b, prediction)]
        gray = [image[0] for image in images]
        if len({image.shape for image in gray}) != 1:
            raise ValueError("Source and prediction sizes differ; evaluation never resizes inputs")
        gt = None if target is None else read_image(target)
        if gt is not None and gt[0].shape != gray[0].shape:
            raise ValueError("Ground-truth size differs from the prediction")
        tensor = [torch.from_numpy(image.astype(np.float32)) for image in gray]
        integer = [image.astype(np.int32) for image in gray]
        floating = [image.astype(np.float32) for image in gray]
        values, errors = {}, {}
        for name in metrics:
            if "_GT_" in name and gt is None:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if name == "Qy":
                        result = self.qy(*gray)
                    elif name == "PI":
                        result = self.pi(images[2][1])
                    elif name in IVIF_METRICS:
                        original = name.removesuffix("_SRC")
                        args = integer if original in ("MI", "NMI") else floating if original in (
                            "Qabf", "SSIM", "MS_SSIM") else tensor
                        if original in ("EI", "EN", "SF", "AG", "SD"):
                            args = [args[2]]
                        result = getattr(self.reference, original + "_function")(*args)
                    else:
                        metric, space = name.split("_GT_")
                        pred, truth = images[2][space == "RGB"], gt[space == "RGB"]
                        if metric in ("MSE", "PSNR"):
                            mse = float(np.mean(((pred.astype(np.float64) - truth) / 255.0) ** 2))
                            result = mse if metric == "MSE" else math.inf if mse == 0 else -10 * math.log10(mse)
                        elif metric in ("SSIM", "MS_SSIM"):
                            pairs = [(pred, truth)] if space == "Y" else [
                                (pred[..., channel], truth[..., channel]) for channel in range(3)]
                            function = getattr(self.reference, metric.lower())
                            result = np.mean([float(function(p.astype(np.float32), t.astype(np.float32)))
                                              for p, t in pairs])
                        elif metric.startswith("LPIPS_"):
                            result = self.lpips(pred, truth, metric.removeprefix("LPIPS_").lower())
                        else:
                            raise ValueError(f"Unknown metric: {name}")
                result = float(result)
                if result == math.inf and name.startswith("PSNR"):
                    values[name] = "inf"
                elif math.isfinite(result):
                    values[name] = result
                else:
                    raise FloatingPointError("Metric returned a non-finite value")
            except Exception as error:
                values[name] = None
                errors[name] = f"{type(error).__name__}: {error}"
        return values, errors
