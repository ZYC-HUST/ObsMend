"""Yang Qy using the Yu Liu MFIF (2019) Gaussian/valid evaluation convention.

Independent PyTorch implementation of the documented equations. Inputs are
native-size uint8 PIL luminance. Historical IVIF_ZOO code remains untouched.
Reference: https://github.com/yuliu316316/MFIF/blob/master/evaluation/objective_metrics/metricYang.m
"""
import numpy as np
import torch
from torch.nn import functional as F

PROTOCOL = {
    "version": "qy_yuliu2019_gaussian_valid_fp64_uint8_v1",
    "reference": "https://raw.githubusercontent.com/yuliu316316/MFIF/267c081b8f3dd29cc62284463ca1cd16dc9b352a/evaluation/objective_metrics/metricYang.m",
    "input": "PIL convert(L), uint8 0..255, native resolution; no rescaling or resizing",
    "window": "normalized outer-product 7x7 Gaussian, sigma=1.5; valid filtering",
    "arithmetic": "float64, separable convolution, no autocast/TF32",
    "C1": 2e-16, "C2": 2e-16, "source_similarity_threshold": 0.75,
    "aggregation": "mean over all valid window centers; source-variance weighted SSIM if S_AB>=.75 else max(S_AF,S_BF)",
    "flat_lambda": "0.5 if both source variances are zero",
    "roundoff": "For uint8 inputs only: |E[X^2]-mu^2| <= 64*eps64*(|E[X^2]|+mu^2+1) is exact flat variance 0; cov=0 when either operand has zero variance. Larger negative variance is an error. No score clipping.",
    "variant_note": "Gaussian MFIF-reference variant; IPOL uses a different default window. Not a claim of bitwise MATLAB parity or unique universal Qy convention.",
    "changed_from_legacy": ["normalized isotropic 2D Gaussian instead of a 1D Gaussian repeated seven times", "valid windows instead of zero padding", "Yang reference C1=C2=2e-16 instead of generic SSIM constants", "symmetric .5 flat-source fallback instead of epsilon-biased variance division", "documented FP64 roundoff-only zero-variance handling"],
}


class YangQy:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        x = np.arange(-3, 4, dtype=np.float64)
        g = np.exp(-(x*x)/(2*1.5**2))
        g /= g.sum()
        self.g = torch.as_tensor(g, device=self.device).reshape(1, 1, 1, 7)

    def tensor(self, image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 2:
            raise ValueError("Qy requires a 2D uint8 luminance image")
        if min(image.shape) < 11:
            raise ValueError("Reference requires image dimensions >=11")
        return torch.as_tensor(np.ascontiguousarray(image), device=self.device, dtype=torch.float64)

    def blur(self, images):
        # Moment maps are batch elements: one channel, a shared separable kernel.
        x = torch.stack(images).unsqueeze(1)
        return F.conv2d(F.conv2d(x, self.g), self.g.transpose(-1, -2))[:, 0]

    @staticmethod
    def variance(second, mean):
        raw = second-mean.square()
        tol = 64*np.finfo(np.float64).eps*(second.abs()+mean.square()+1)
        if bool((raw < -tol).any()):
            raise FloatingPointError("Negative variance exceeds FP64 roundoff bound")
        return torch.where(raw.abs() <= tol, torch.zeros_like(raw), raw)

    @staticmethod
    def ssim(mx, my, vx, vy, raw_cov):
        cov = torch.where((vx == 0) | (vy == 0), torch.zeros_like(raw_cov), raw_cov)
        return ((2*mx*my+2e-16)*(2*cov+2e-16))/((mx.square()+my.square()+2e-16)*(vx+vy+2e-16))

    @torch.inference_mode()
    def prepare(self, a, b):
        if a.shape != b.shape:
            raise ValueError("Source dimensions must match")
        a, b = self.tensor(a), self.tensor(b)
        ma, mb, aa, bb, ab = self.blur([a, b, a*a, b*b, a*b]).unbind(0)
        va, vb = self.variance(aa, ma), self.variance(bb, mb)
        sab = self.ssim(ma, mb, va, vb, ab-ma*mb)
        total = va+vb
        weight = torch.where(total == 0, torch.full_like(total, .5), va/torch.where(total == 0, torch.ones_like(total), total))
        return dict(a=a, b=b, ma=ma, mb=mb, va=va, vb=vb,
                    redundant=sab >= .75, weight=weight)

    @torch.inference_mode()
    def evaluate(self, condition, fused):
        f = self.tensor(fused)
        if f.shape != condition["a"].shape:
            raise ValueError("Fused dimensions must match native source dimensions")
        mf, ff, af, bf = self.blur([f, f*f, condition["a"]*f, condition["b"]*f]).unbind(0)
        vf = self.variance(ff, mf)
        sa = self.ssim(condition["ma"], mf, condition["va"], vf, af-condition["ma"]*mf)
        sb = self.ssim(condition["mb"], mf, condition["vb"], vf, bf-condition["mb"]*mf)
        score_map = torch.where(condition["redundant"], condition["weight"]*sa+(1-condition["weight"])*sb, torch.maximum(sa, sb))
        score = float(score_map.mean().item())
        if not np.isfinite(score) or not -1.00000001 <= score <= 1.00000001:
            raise FloatingPointError(f"Invalid Yang Qy score: {score}")
        return score

    def __call__(self, a, b, f):
        return self.evaluate(self.prepare(a, b), f)
