"""Versioned RGB output protocol shared by training validation and inference.

The caller crops sampled/padded tensors to the original image before this
module. Order: per-image joint-RGB min-max -> optional raw RGB residual ->
source-LF correction -> clipping -> (caller) uint8 rounding. No second min-max
or intermediate clipping is permitted on the calibrated path.
"""
from collections.abc import Mapping
from functools import lru_cache
import math

import torch
from torch.nn import functional as F


PROTOCOLS = ('official_raw', 'terminal1_preLF', 'mfif_terminal1_sourceLF16_v1')
DEFAULT_PROTOCOL = PROTOCOLS[-1]


def normalize_sampling_options(config_or_name=None):
    """Return the complete immutable numerical identity of one protocol.

Accept a protocol name or the normalized dictionary returned here. A training
configuration may pass its ``sampling_protocol`` string explicitly; this
function intentionally does not guess protocols from unrelated config fields.
    """
    if config_or_name is None:
        name = DEFAULT_PROTOCOL
        supplied = {}
    elif isinstance(config_or_name, str):
        name, supplied = config_or_name, {}
    elif isinstance(config_or_name, Mapping):
        supplied = dict(config_or_name)
        name = supplied.get('protocol', DEFAULT_PROTOCOL)
    else:
        raise ValueError('sampling options must be a protocol string or mapping')
    if name not in PROTOCOLS:
        raise ValueError(f'Unknown sampling protocol {name!r}; expected one of {PROTOCOLS}')
    options = dict(protocol=name, terminal_alpha_one=name != 'official_raw',
                   source_lf=name == DEFAULT_PROTOCOL, sigma=16.0, kernel_size=97)
    for key, value in supplied.items():
        if key not in options or value != options[key]:
            raise ValueError(f'Sampling protocol {name!r} has fixed {key!r}; got {value!r}')
    return options


def _check_rgb(x, label):
    if (not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[1] != 3
            or min(x.shape[0], x.shape[-2], x.shape[-1]) < 1 or not x.is_floating_point()):
        raise ValueError(f'{label} must be a nonempty floating Bx3xHxW tensor')


def _reflect101_indices(size, radius, device):
    # Unlike torch reflect-pad, BORDER_REFLECT_101 permits radius >= image size.
    # A singleton dimension consists of repetitions of that one pixel (OpenCV).
    positions = torch.arange(-radius, size + radius, device=device)
    if size == 1:
        return torch.zeros_like(positions)
    period = 2 * (size - 1)
    folded = positions.remainder(period)
    return torch.minimum(folded, period - folded).long()


@lru_cache(maxsize=8)
def _gaussian_cpu_kernel(sigma, kernel_size):
    coords = torch.arange(kernel_size, dtype=torch.float64) - kernel_size // 2
    kernel = torch.exp(-coords.square() / (2 * sigma * sigma))
    return (kernel / kernel.sum()).float()


def gaussian_blur_tensor(x, sigma=16.0, kernel_size=97):
    """Differentiable FP32 RGB Gaussian with OpenCV REFLECT_101 semantics.

Separable 1-D convolution avoids a 97x97 dense kernel. Reflection is defined
for every positive image size, including images smaller than the kernel.
    """
    _check_rgb(x, 'Gaussian input')
    if (isinstance(sigma, bool) or not isinstance(sigma, (int, float))
            or not math.isfinite(sigma) or sigma <= 0):
        raise ValueError('sigma must be finite and positive')
    if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError('kernel_size must be a positive odd integer')
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        radius = kernel_size // 2
        kernel = _gaussian_cpu_kernel(float(sigma), kernel_size).to(device=x.device)
        horizontal = kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1)
        vertical = kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1)
        padded = x.index_select(-1, _reflect101_indices(x.shape[-1], radius, x.device))
        result = F.conv2d(padded, horizontal, groups=3)
        padded = result.index_select(-2, _reflect101_indices(x.shape[-2], radius, x.device))
        return F.conv2d(padded, vertical, groups=3)


gaussian_lowpass = gaussian_blur_tensor


def source_lf_calibrate(pred, a, b):
    """C(pred)=clip(pred+G16((A+B)/2)-G16(pred),0,1), without requantization.

Sources use [0,1] RGB; pred may exceed that range after residual refinement.
The only clipping occurs after the low-frequency correction.
    """
    _check_rgb(pred, 'Prediction')
    for value, label in ((a, 'Source A'), (b, 'Source B')):
        _check_rgb(value, label)
        if value.shape != pred.shape or value.device != pred.device:
            raise ValueError('Prediction and both sources must have identical shape and device')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred = pred.float()
        reference = (a.float() + b.float()) * 0.5
        return (pred + gaussian_blur_tensor(reference) - gaussian_blur_tensor(pred)).clamp(0, 1)


def joint_rgb_minmax(raw):
    """Original per-image/global-RGB mapping; constant images map to zeros.

The constant-image guard defines the previously undefined zero-range case;
ordinary nonconstant images use the original formula without an epsilon bias.
    """
    _check_rgb(raw, 'Raw sample')
    raw = raw.float()
    lo = raw.amin(dim=(1, 2, 3), keepdim=True)
    span = raw.amax(dim=(1, 2, 3), keepdim=True) - lo
    return (raw - lo) / torch.where(span > 0, span, torch.ones_like(span))


def process_sample(raw, sources01, protocol=DEFAULT_PROTOCOL, model=None, refine=True):
    """Process a *cropped* RGB sample, keeping all diagnostic floating outputs.

sources01 is concatenated [A,B] in [0,1]. A model's refine_rgb(a,b,p) returns
the un-clipped P+delta tensor. Setting refine=False bypasses it for the matched
backbone baseline. Calibration is applied exactly once in either case.
    """
    options = normalize_sampling_options(protocol)
    _check_rgb(raw, 'Raw sample')
    if (not isinstance(sources01, torch.Tensor) or sources01.ndim != 4
            or sources01.shape != (raw.shape[0], 6, *raw.shape[-2:])
            or sources01.device != raw.device or not sources01.is_floating_point()):
        raise ValueError('sources01 must be floating [A,B] Bx6xHxW matching cropped raw output')
    if type(refine) is not bool:
        raise ValueError('refine must be a bool')
    a, b = sources01[:, :3].float(), sources01[:, 3:6].float()
    pre_lf = joint_rgb_minmax(raw)
    refined = pre_lf
    if refine and model is not None and hasattr(model, 'refine_rgb'):
        refined = model.refine_rgb(a, b, pre_lf)
        _check_rgb(refined, 'Refinement result')
        if refined.shape != pre_lf.shape or refined.device != pre_lf.device:
            raise ValueError('refine_rgb must preserve the RGB shape and device')
        refined = refined.float()
    fusion = (source_lf_calibrate(refined, a, b) if options['source_lf']
              else refined.clamp(0, 1))
    return dict(preLF=pre_lf, refined_preLF=refined, fusion=fusion)
