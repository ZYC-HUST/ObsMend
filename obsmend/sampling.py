"""Content-only adapter for the pinned Mask-DiFuser MFF DDIM equations.

Adapted from Linfeng-Tang/Mask-DiFuser, Diffusion/diffusion.py at
9574766fe0ed96c2b8be3b1a63e6998c0a08b768; original authors retain their rights.
By default only condition preparation and the denoiser call change. The
explicit ``terminal_alpha_one`` option changes only the final next alpha;
upstream t+1 current-alpha indexing, clipping and random draw order remain.
"""
import time

import torch

# Importing the local models registers the pinned upstream import path.
from obsmend.models import ContentOnlyUNet  # noqa: F401
from Diffusion.diffusion import GaussianDiffusionSampler, extract


def validate_ddim_steps(steps, total=1000):
    """Avoid ambiguous counts and the upstream t+1 out-of-range endpoint."""
    if (isinstance(steps, bool) or not isinstance(steps, int)
            or steps <= 0 or steps > total // 2 or total % steps):
        raise ValueError(
            f"DDIM steps must divide {total} and be between 1 and {total // 2}; "
            "use e.g. 5, 10, 20, or 50 to preserve the official t+1 schedule")


class ContentOnlyDDIMSampler(GaussianDiffusionSampler):
    """Reuse upstream schedules/buffers and cache only ContentEncoder output."""

    def __init__(self, model, beta_1, beta_T, T, *, terminal_alpha_one=False):
        super().__init__(model, beta_1, beta_T, T)
        if type(terminal_alpha_one) is not bool:
            raise ValueError('terminal_alpha_one must be a bool')
        self.terminal_alpha_one = terminal_alpha_one

    def prepare_condition(self, sources):
        return self.model.encode_condition(sources[:, :3], sources[:, 3:6])

    def predict_noise(self, model_input, t, condition):
        return self.model(model_input, t, content=condition)

    def forward(self, data_concate, ddim=True, ddim_step=None,
                ddim_eta=1., seed=None, type=None):
        if not ddim:
            raise ValueError("The content-only v0 adapter supports DDIM sampling")
        if self.T != 1000:
            raise ValueError("The preserved official sampling protocol uses T=1000")
        validate_ddim_steps(ddim_step, self.T)
        if data_concate.ndim != 4 or data_concate.shape[1] != 6:
            raise ValueError("sampling input must be Bx6xHxW, concatenated as [A, B]")
        if seed is None:
            raise ValueError("an explicit sampling seed is required")

        torch.manual_seed(seed)
        device = data_concate.device
        # Keep this draw before condition encoding, just as in the official path.
        y_t = torch.randn_like(data_concate[:, :3]).to(device)
        start = time.time()
        content = self.prepare_condition(data_concate)
        total_time = time.time() - start
        stride = int(1000 / ddim_step)
        seq = range(0, 1000, stride)
        seq_next = [-1] + list(seq[:-1])

        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(y_t.shape[0]) * i).to(device).long()
            next_t = (torch.ones(y_t.shape[0]) * j).to(device).long()
            at = extract(self.alphas_bar.to(device), (t + 1).long(), y_t.shape)
            at_next = (torch.ones_like(at) if j == -1 and self.terminal_alpha_one else
                       extract(self.alphas_bar.to(device), (next_t + 1).long(), y_t.shape))
            model_input = torch.cat([data_concate, y_t], dim=1).float()
            start = time.time()
            eps = self.predict_noise(model_input, t, content)
            y0_pred = (y_t - eps * (1 - at).sqrt()) / at.sqrt()
            if type == 'MFF':
                y0_pred = torch.clip(y0_pred, -1.5, 1)
            elif type == 'Med':
                y0_pred = torch.clip(y0_pred, -1., 3)
            else:
                y0_pred = torch.clip(y0_pred, -1, 1)
            c1 = ddim_eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            y_t = (at_next.sqrt() * y0_pred
                   + c1 * torch.randn_like(data_concate[:, :3]) + c2 * eps)
            total_time += time.time() - start
        return y_t, total_time


class ObservationControlledDDIMSampler(ContentOnlyDDIMSampler):
    """Keep the identical DDIM loop while caching v1 source conditions and KV."""

    def prepare_condition(self, sources):
        if self.model.training:
            raise ValueError("v1 sampling requires model.eval() for source/KV caching")
        # The inherited official loop casts [A,B,x_t] to float32 before every
        # model call. Match that source dtype even if callers supplied FP16 or
        # BF16 observations; this does not change the loop's noise draw order.
        sources = sources.float()
        return self.model.encode_condition(sources[:, :3], sources[:, 3:6], cache_kv=True)

    def predict_noise(self, model_input, t, condition):
        return self.model(model_input, t, condition=condition)
