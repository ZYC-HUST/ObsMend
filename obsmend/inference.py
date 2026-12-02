"""Native-resolution inference shared by the CLI and evaluation tools."""
import torch

from .core import ddim, STAGED_ARCHITECTURES
from .postprocess import process_sample


@torch.inference_mode()
def native_fusion(model, a, b, sid="pair", steps=5, seed=3407, protocol=None, refine=True):
    """Pad, sample, crop, normalize, repair, and calibrate exactly once.

    Inputs are aligned B=1 RGB images in [0, 1]. The output has the original
    spatial size; no resizing, tiling, or test-time augmentation is applied.
    """
    if a.ndim != 4 or a.shape[0] != 1 or a.shape[1] != 3 or b.shape != a.shape:
        raise ValueError("Expected equally sized 1x3xHxW source tensors")
    h, w = a.shape[-2:]
    hp, wp = (h + 15) // 16 * 16, (w + 15) // 16 * 16

    def indices(size, padded):
        if size == 1:
            return torch.zeros(padded, device=a.device, dtype=torch.long)
        x = torch.arange(padded, device=a.device) % (2 * (size - 1))
        return torch.minimum(x, 2 * (size - 1) - x)

    iy, ix = indices(h, hp), indices(w, wp)
    pa = a.index_select(-2, iy).index_select(-1, ix) * 2 - 1
    pb = b.index_select(-2, iy).index_select(-1, ix) * 2 - 1
    protocol = protocol or getattr(model, "sampling_protocol", "official_raw")
    y = ddim(model, pa, pb, sid, steps, seed, raw=True, protocol=protocol)[:, :, :h, :w]
    return process_sample(y, torch.cat([a, b], 1), protocol,
                          model=model if model.architecture in STAGED_ARCHITECTURES else None,
                          refine=refine)["fusion"]
