"""Update-based schedules, EMA, and supervised objectives for ObsMend.

Backbone supervision always sees the pre-calibration x0 estimate.  The detail
objective sees the final calibrated RGB image and real, independently generated
training inputs; it never uses predicted confidence to select evaluation pixels.
"""
import contextlib
import copy
import math

import torch
from torch import nn
import torch.nn.functional as F


class UpdateLRSchedule:
    """Set the LR used by update s (1-based), before optimizer.step().

    warmup_block=25 reproduces the old first 25000 actual update LRs.
    A block of 1 produces an explicitly different, per-update warmup.
    """
    def __init__(self, optimizer, total_updates, warmup_updates=25000,
                 warmup_block=25, start_lr=5e-5, peak_lr=1e-4, min_lr=1e-6):
        if int(total_updates) != total_updates or total_updates < 2:
            raise ValueError('total_updates must be an integer >= 2')
        if int(warmup_updates) != warmup_updates or not 0 <= warmup_updates < total_updates - 1:
            raise ValueError('warmup_updates must leave at least two cosine updates')
        if int(warmup_block) != warmup_block or warmup_block < 1:
            raise ValueError('warmup_block must be a positive integer')
        if warmup_updates and warmup_updates % warmup_block:
            raise ValueError('warmup_updates must be divisible by warmup_block')
        if not all(math.isfinite(x) for x in (start_lr, peak_lr, min_lr)):
            raise ValueError('learning rates must be finite')
        if not 0 <= min_lr <= start_lr <= peak_lr or peak_lr <= 0:
            raise ValueError('require 0 <= min_lr <= start_lr <= peak_lr, peak_lr > 0')
        self.optimizer = optimizer
        self.config = dict(total_updates=int(total_updates), warmup_updates=int(warmup_updates),
                           warmup_block=int(warmup_block), start_lr=float(start_lr),
                           peak_lr=float(peak_lr), min_lr=float(min_lr))
        self.last_update = 0
        self._set_lr(start_lr if warmup_updates else peak_lr)

    def lr_at(self, update):
        c = self.config
        if int(update) != update or not 1 <= update <= c['total_updates']:
            raise ValueError('update must be in [1, total_updates]')
        w = c['warmup_updates']
        if update <= w:
            completed = ((update - 1) // c['warmup_block']) * c['warmup_block']
            return c['start_lr'] + (c['peak_lr'] - c['start_lr']) * completed / w
        p = (update - (w + 1)) / (c['total_updates'] - (w + 1))
        return c['min_lr'] + .5 * (c['peak_lr'] - c['min_lr']) * (1 + math.cos(math.pi * p))

    def _set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group['lr'] = lr

    def set_update(self, update):
        lr = self.lr_at(update)
        self._set_lr(lr)
        self.last_update = int(update)
        return lr

    def state_dict(self):
        return dict(version=1, config=copy.deepcopy(self.config), last_update=self.last_update)

    def load_state_dict(self, state):
        if state.get('version') != 1 or state['config'] != self.config:
            raise ValueError('LR schedule configuration mismatch')
        update = state['last_update']
        if update == 0:
            self.last_update = 0
            self._set_lr(self.config['start_lr'] if self.config['warmup_updates'] else self.config['peak_lr'])
        else:
            self.set_update(update)


def _unwrap(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


class ModelEMA:
    """FP32 shadow parameters; buffers and fixed parameters are copied exactly."""
    def __init__(self, model, decay=.999, start_step=0):
        if not 0 <= decay < 1 or int(start_step) != start_step or start_step < 0:
            raise ValueError('invalid EMA decay/start_step')
        self.decay, self.start_step, self.num_updates = float(decay), int(start_step), 0
        self.shadow = {key: self._clone(value) for key, value in _unwrap(model).state_dict().items()}

    @staticmethod
    def _clone(value):
        value = value.detach()
        return value.float().clone() if value.is_floating_point() else value.clone()

    @torch.no_grad()
    def update(self, model):
        model = _unwrap(model)
        state = model.state_dict()
        if state.keys() != self.shadow.keys():
            raise ValueError('EMA model keys changed')
        parameters = dict(model.named_parameters())
        for name, value in state.items():
            shadow = self.shadow[name]
            if shadow.shape != value.shape:
                raise ValueError(f'EMA shape mismatch for {name}')
            value = value.detach().to(device=shadow.device, dtype=shadow.dtype)
            if name in parameters and parameters[name].requires_grad and shadow.is_floating_point():
                shadow.mul_(self.decay).add_(value, alpha=1 - self.decay)
            else:
                shadow.copy_(value)
        self.num_updates += 1

    @contextlib.contextmanager
    def apply(self, model):
        model = _unwrap(model)
        original = {key: value.detach().clone() for key, value in model.state_dict().items()}
        try:
            model.load_state_dict(self.shadow, strict=True)
            yield model
        finally:
            model.load_state_dict(original, strict=True)

    def state_dict(self):
        return dict(version=1, decay=self.decay, start_step=self.start_step,
                    num_updates=self.num_updates,
                    shadow={key: value.detach().clone() for key, value in self.shadow.items()})

    def load_state_dict(self, state):
        if state.get('version') != 1 or state['decay'] != self.decay:
            raise ValueError('EMA version/decay mismatch')
        if state['shadow'].keys() != self.shadow.keys():
            raise ValueError('EMA checkpoint keys mismatch')
        if state['num_updates'] < 0 or state['start_step'] < 0:
            raise ValueError('EMA counts must be nonnegative')
        for name, value in state['shadow'].items():
            if value.shape != self.shadow[name].shape:
                raise ValueError(f'EMA checkpoint shape mismatch for {name}')
            self.shadow[name].copy_(value.to(self.shadow[name]))
        self.start_step, self.num_updates = int(state['start_step']), int(state['num_updates'])


# Compute SSIM in the display RGB domain by default. The explicit
# 'official' option supports checkpoints trained in the centered domain.
BACKBONE_DEFAULTS = dict(version=1, aux_start=5000, aux_ramp=0, ssim_range='zero_one',
    epsilon_weight=100., color_weight=100., image_weight=5., ssim_weight=5.,
    lpips_weight=10., lf_weight=0.)
DETAIL_DEFAULTS = dict(version=1, pixel_loss='charbonnier', charbonnier_epsilon=1e-3,
    pixel_weight=1., gradient_weight=.1, laplacian_weight=.05, reliability_weight=.05,
    reliability_tau=.03, reliability_window=7, reliability_gradient_weight=.5,
    mse_weight=0., delta_lf_weight=0.)


def _normalize_options(options, defaults):
    if options is None:
        return defaults.copy()
    if not isinstance(options, dict) or set(options) - set(defaults):
        raise ValueError(f'Unknown loss options: {set(options) - set(defaults) if isinstance(options, dict) else options}')
    result = {**defaults, **options}
    if result['version'] != 1:
        raise ValueError('Only loss options version 1 is supported')
    for key, value in result.items():
        if key.endswith('_weight') and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ValueError(f'{key} must be finite and nonnegative')
    return result


def normalize_backbone_loss_options(options=None):
    result = _normalize_options(options, BACKBONE_DEFAULTS)
    if result['ssim_range'] not in ('official', 'zero_one'):
        raise ValueError('ssim_range must be official or zero_one')
    for key in ('aux_start', 'aux_ramp'):
        if not isinstance(result[key], int) or result[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    return result


def normalize_detail_loss_options(options=None):
    result = _normalize_options(options, DETAIL_DEFAULTS)
    if result['pixel_loss'] not in ('charbonnier', 'l1'):
        raise ValueError('pixel_loss must be charbonnier or l1')
    for key in ('charbonnier_epsilon', 'reliability_tau'):
        if not isinstance(result[key], (float, int)) or not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    w = result['reliability_window']
    if not isinstance(w, int) or w < 1 or w % 2 != 1:
        raise ValueError('reliability_window must be a positive odd integer')
    return result


def _per_sample(x):
    return x.reshape(x.shape[0], -1).mean(1)


class BackboneObjective(nn.Module):
    """Original effective coefficients with corrected [0,1] SSIM by default.

    Optional supplied `perceptual` is useful for offline tests. Production defaults
    to the same frozen LPIPS-VGG loss as v1; fusion weights remain random.
    Set ssim_range='official' explicitly to reproduce the centered SSIM objective.
    """
    def __init__(self, model, options=None, perceptual=None):
        super().__init__()
        self.model = model
        self.options = normalize_backbone_loss_options(options)
        self.register_buffer('alphas_bar', torch.cumprod(1 - torch.linspace(1e-4, .02, 1000).double(), 0))
        if perceptual is None and self.options['lpips_weight']:
            import lpips
            perceptual = lpips.LPIPS(net='vgg')
        self.perceptual = perceptual
        if self.perceptual is not None:
            self.perceptual.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()
        return self

    def forward(self, gt, cond, update, *, t=None, noise=None, diagnostics=False):
        if gt.ndim != 4 or gt.shape[1] != 3 or cond.shape != (gt.shape[0], 6, *gt.shape[-2:]):
            raise ValueError('Expected GT Bx3xHxW and source condition Bx6xHxW')
        if not isinstance(update, int) or update < 1:
            raise ValueError('update must be a positive, 1-based optimizer update')
        c = self.options
        t = torch.randint(1000, (gt.shape[0],), device=gt.device) if t is None else t
        noise = torch.randn_like(gt) if noise is None else noise
        if t.shape != (gt.shape[0],) or t.dtype != torch.long or noise.shape != gt.shape:
            raise ValueError('Invalid explicit timestep/noise shapes or dtype')
        alpha = self.alphas_bar[t].float().view(-1, 1, 1, 1)
        yt = alpha.sqrt() * gt + (1 - alpha).sqrt() * noise
        eps = self.model(torch.cat([cond, yt], 1).float(), t)
        # Full precision reconstruction and auxiliary losses under BF16 training.
        with torch.autocast(device_type=gt.device.type, enabled=False):
            gt, eps, noise, yt = gt.float(), eps.float(), noise.float(), yt.float()
            raw = (yt - (1 - alpha).sqrt() * eps) / alpha.sqrt()
            x0 = raw.clamp(-1, 1)
            x01, gt01 = (x0 + 1) / 2, (gt + 1) / 2
            factor = float(update > c['aux_start']) if not c['aux_ramp'] else min(1., max(0., (update - c['aux_start']) / c['aux_ramp']))
            zeros = eps.new_zeros(gt.shape[0])
            per = dict(epsilon_mse=_per_sample((eps - noise).square()),
                       x0_mse=_per_sample((x0 - gt).square()),
                       outlier_ratio=_per_sample((raw.abs() > 1).float()))
            compute_aux = factor > 0 or diagnostics
            if compute_aux:
                # Preserve original double-normalization color loss exactly.
                p, g = F.normalize(x0, p=2, dim=1), F.normalize(gt, p=2, dim=1)
                per['color'] = _per_sample(1 - F.cosine_similarity(p, g, dim=1))
                if c['ssim_weight'] or diagnostics:
                    from kornia.losses import ssim_loss
                    # Fixed inverse normalization, not per-image min/max. Only
                    # SSIM changes domain; epsilon, color, MSE and LPIPS do not.
                    sx, sg = (x01, gt01) if c['ssim_range'] == 'zero_one' else (x0, gt)
                    per['dssim'] = _per_sample(ssim_loss(sx, sg, window_size=11, max_val=1., reduction='none'))
                else:
                    per['dssim'] = zeros
                per['lpips'] = (_per_sample(self.perceptual(gt, x0))
                                if self.perceptual is not None else zeros)
                if c['lf_weight'] or diagnostics:
                    from obsmend.postprocess import gaussian_lowpass
                    per['lf'] = _per_sample((gaussian_lowpass(x01) - gaussian_lowpass(gt01)).abs())
                else:
                    per['lf'] = zeros
            else:
                per.update(color=zeros, dssim=zeros, lpips=zeros, lf=zeros)
            total = c['epsilon_weight'] * per['epsilon_mse'] + factor * (
                c['color_weight'] * per['color'] + c['image_weight'] * per['x0_mse'] +
                c['ssim_weight'] * per['dssim'] + c['lpips_weight'] * per['lpips'] + c['lf_weight'] * per['lf'])
            result = {key: value.mean() for key, value in per.items()}
            result.update(total=total.mean(), aux_factor=eps.new_tensor(factor))
            if diagnostics:
                result['t_buckets'] = {}
                for lo in range(0, 1000, 200):
                    mask = (t >= lo) & (t < lo + 200)
                    count = int(mask.sum().item())
                    # Sums and counts permit correct cross-rank/microbatch aggregation.
                    result['t_buckets'][f'{lo:03d}-{lo+199:03d}'] = dict(
                        count=count, **{key + '_sum': float(value.detach()[mask].sum().item())
                                       for key, value in per.items()})
        return result


def _filtered(x, kernel):
    channels = x.shape[1]
    weight = x.new_tensor(kernel).view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), weight, groups=channels)


def spatial_gradients(x):
    """Signed Sobel derivatives, normalized by 8, on all RGB channels."""
    gx = _filtered(x, [[-1/8, 0., 1/8], [-2/8, 0., 2/8], [-1/8, 0., 1/8]])
    gy = _filtered(x, [[-1/8, -2/8, -1/8], [0., 0., 0.], [1/8, 2/8, 1/8]])
    return gx, gy


def spatial_laplacian(x):
    return _filtered(x, [[0., .25, 0.], [.25, -1., .25], [0., .25, 0.]])


@torch.no_grad()
def reliability_target(source, gt, tau=.03, window=7, gradient_weight=.5):
    """Independent observation fidelity target; not a physical focus label.

    Mean RGB error plus signed gradient error is averaged locally. Both sources
    can independently score near 1 (both good) or near 0 (neither trustworthy).
    """
    source, gt = source.float(), gt.float()
    sg, gg = spatial_gradients(source), spatial_gradients(gt)
    error = (source - gt).abs().mean(1, keepdim=True)
    error = error + gradient_weight * .5 * sum((s - g).abs().mean(1, keepdim=True) for s, g in zip(sg, gg))
    error = F.avg_pool2d(F.pad(error, (window//2,) * 4, mode='replicate'), window, stride=1)
    return torch.exp(-error / tau)


class DetailObjective(nn.Module):
    """Final-RGB supervision with optional raw-residual low-frequency penalty.

    mse_weight multiplies mean((pred - gt)**2), after the caller's single LF
    calibration. delta_lf_weight multiplies mean(G16(details['delta'])**2),
    before calibration. Both default to zero, preserving the original target.
    The latter constrains an otherwise weakly identified residual direction;
    it does not add another high-pass operation to the forward image path.
    """
    def __init__(self, options=None):
        super().__init__()
        self.options = normalize_detail_loss_options(options)

    def forward(self, pred, gt, a, b, details=None, *, diagnostics=False):
        if pred.shape != gt.shape or a.shape != gt.shape or b.shape != gt.shape:
            raise ValueError('Detail objective expects equally shaped RGB images')
        c = self.options
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, gt, a, b = (x.float() for x in (pred, gt, a, b))
            error = pred - gt
            if c['pixel_loss'] == 'l1':
                pixel = error.abs().mean()
            else:
                pixel = ((error.square() + c['charbonnier_epsilon'] ** 2).sqrt() - c['charbonnier_epsilon']).mean()
            mse = error.square().mean()
            pg, gg = spatial_gradients(pred), spatial_gradients(gt)
            gradient = .5 * sum((p - g).abs().mean() for p, g in zip(pg, gg))
            laplacian = (spatial_laplacian(pred) - spatial_laplacian(gt)).abs().mean()
            reliability = pred.new_zeros(())
            scores = []
            if c['reliability_weight'] and details is not None:
                for source, name in ((a, 'reliability_a'), (b, 'reliability_b')):
                    maps = details.get(name, [])
                    if not maps:
                        continue
                    target = reliability_target(source, gt, c['reliability_tau'],
                                                c['reliability_window'], c['reliability_gradient_weight'])
                    for score in maps:
                        # Supervise absolute spatial trust, not equality of every
                        # latent channel; channel distinctions get image-loss signal.
                        mean_score = score.float().mean(1, keepdim=True)
                        resized = F.interpolate(target, size=score.shape[-2:], mode='area')
                        scores.append(F.binary_cross_entropy(mean_score.clamp(1e-6, 1-1e-6), resized))
                if scores:
                    reliability = torch.stack(scores).mean()
            delta_lf = None
            delta_lf_mse = pred.new_zeros(())
            if c['delta_lf_weight'] or (diagnostics and details is not None and 'delta' in details):
                delta = None if details is None else details.get('delta')
                if (not isinstance(delta, torch.Tensor) or delta.shape != pred.shape
                        or delta.device != pred.device or not delta.is_floating_point()):
                    raise ValueError('Raw residual penalty/diagnostics require details["delta"] matching pred')
                from obsmend.postprocess import gaussian_lowpass
                # Exactly the same sigma=16/kernel=97/REFLECT_101 operator as
                # source_lf_calibrate; the unclipped raw delta retains gradients.
                delta_lf = gaussian_lowpass(delta.float())
                delta_lf_mse = delta_lf.square().mean()
            total = c['pixel_weight'] * pixel + c['gradient_weight'] * gradient + c['laplacian_weight'] * laplacian + c['reliability_weight'] * reliability
            # Skip disabled terms to preserve the configured forward value
            # and image-loss gradient.
            if c['mse_weight']:
                total = total + c['mse_weight'] * mse
            if c['delta_lf_weight']:
                total = total + c['delta_lf_weight'] * delta_lf_mse
            result = dict(total=total, pixel=pixel, gradient=gradient,
                          laplacian=laplacian, reliability=reliability, mse=mse,
                          delta_lf_mse=delta_lf_mse)
            if diagnostics:
                result.update(detail_error_diagnostics(pred, gt, details, delta_lf=delta_lf))
        return result


@torch.no_grad()
def detail_error_diagnostics(pred, gt, details=None, *, delta_lf=None):
    """Detached per-image tail and raw-head statistics, averaged over the batch.

    The tail is ceil(1% of RGB scalar elements), selected separately per image.
    Its SSE is an absolute sum, its MSE contribution divides by *all* elements,
    and its SSE share divides by the complete SSE. The absolute contribution is
    needed because a larger share alone need not mean a worse error tail.
    Calling this helper does not alter the objective or select training pixels.
    """
    if pred.ndim != 4 or pred.shape[1] != 3 or pred.shape != gt.shape or pred.shape[0] < 1:
        raise ValueError('Detail diagnostics expect nonempty matching Bx3xHxW images')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        square_error = (pred.float() - gt.float()).square().flatten(1)
        count = square_error.shape[1]
        k = max(1, math.ceil(count * .01))
        sse = square_error.sum(1)
        tail_sse = square_error.topk(k, dim=1, sorted=False).values.sum(1)
        # The exact-GT case has no error tail; define its share as zero.
        share = tail_sse / torch.where(sse > 0, sse, torch.ones_like(sse))
        result = dict(error_sse=sse.mean(), tail01_sse=tail_sse.mean(),
                      tail01_mse_contribution=(tail_sse / count).mean(),
                      tail01_mse=(tail_sse / k).mean(), tail01_sse_share=share.mean(),
                      tail01_element_count=pred.new_tensor(float(k)),
                      pred_clip_endpoint_fraction=((pred <= 0) | (pred >= 1)).float().mean())
        if details is not None and 'delta' in details:
            delta = details['delta']
            if (not isinstance(delta, torch.Tensor) or delta.shape != pred.shape
                    or delta.device != pred.device or not delta.is_floating_point()):
                raise ValueError('Detail diagnostics require raw delta matching pred')
            delta = delta.float()
            if delta_lf is None:
                from obsmend.postprocess import gaussian_lowpass
                delta_lf = gaussian_lowpass(delta)
            result.update(delta_mean=delta.mean(), delta_abs_mean=delta.abs().mean(),
                          delta_channel_mean_square=delta.mean((-2, -1)).square().mean(),
                          delta_lf_abs_mean=delta_lf.abs().mean(),
                          delta_abs_gt_04_fraction=(delta.abs() > .4).float().mean(),
                          delta_abs_max=delta.abs().flatten(1).amax(1).mean())
        if details is not None:
            for index, scale in enumerate(details.get('scales', [])):
                if 'compensation_gate' in scale:
                    gate = scale['compensation_gate'].detach().float()
                    result[f'gate_s{index}_mean'] = gate.mean()
                    result[f'gate_s{index}_gt_09_fraction'] = (gate > .9).float().mean()
                if 'confidence' in scale:
                    result[f'confidence_s{index}_mean'] = scale['confidence'].detach().float().mean()
        return result
