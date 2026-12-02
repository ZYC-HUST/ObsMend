"""Exact CPU acceleration of the pinned pyiqa 0.1.13 PIRM PI implementation.

No installed package files are edited. Install once in each evaluator process.
All gamma/rho arithmetic, SSIM/global_gsm function code objects, forest traversal
and returned NumPy scalar dtypes are preserved. The wrappers leave metric equations, precision and preprocessing unchanged.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path
import threading
import types

import torch
from numba import njit
import pyiqa.archs.nrqm_arch as _nrqm

VERSION = 'pi_exact_cpu_v1'
CACHE_MAX_BYTES = 128 * 1024**2
_EXPECTED = {
    'nrqm_arch.py': '8eea7a89afcc3bd3c27d53c7fa2020ad86ff97edf5a5618bf1947399b3aedfe8',
    'ssim_arch.py': '3303f613d1076f7e0425b894e39d1759e551e01047fcf5c5ce5dfc3adf63a1ac',
    'functions.py': 'bf4f0ad6239fdfc9b321ca513e090ad961d4b5e4c8c42a6df484e923b83472c0',
}
_ORIGINAL_GAMMA = _nrqm.gamma_gen_gauss
_ORIGINAL_GSM = _nrqm.global_gsm
_ORIGINAL_SSIM = _nrqm.ssim_func
_ORIGINAL_FILTER = _ORIGINAL_SSIM.__globals__['filter2']
_ORIGINAL_TREE = _nrqm.tree_regression
_COMPILED_TREE = None
_INSTALLED = False
_LOCK = threading.Lock()


def _file_record(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def dependency_records():
    """Actual original package paths and hashes to include in the protocol."""
    return [_file_record(p) for p in (_nrqm.__file__, _ORIGINAL_SSIM.__code__.co_filename,
                                    _ORIGINAL_FILTER.__code__.co_filename)]


def acceleration_info():
    return dict(version=VERSION, installed=_INSTALLED, implementation=_file_record(__file__),
                dependencies=dependency_records(), numba=metadata.version('numba'),
                cache_max_bytes=CACHE_MAX_BYTES, cache_scope='single global_gsm call; always cleared',
                gamma='original gamma/rho arithmetic; exact descending-table nearest lookup with first-index ties',
                ssim='original code object; original filter2 results cached for first four single-image terms only',
                forest='original tree_regression njit(fastmath=False); preserve pred_value.dtype.type return')


def _nearest_descending(rho, table):
    r = rho.reshape(-1).contiguous()
    position = torch.searchsorted(-table, -r)
    left = (position - 1).clamp(0, table.numel() - 1)
    right = position.clamp(0, table.numel() - 1)
    dl = (r - table[left]).abs()
    dr = (r - table[right]).abs()
    chosen = torch.where(dl <= dr, left, right)
    chosen = torch.where(torch.isfinite(r), chosen, torch.zeros_like(chosen))
    distance = (r - table[chosen]).abs()
    previous = (chosen - 1).clamp_min(0)
    tied = (chosen > 0) & torch.isfinite(r) & ((r - table[previous]).abs() == distance)
    if tied.any():
        positions = torch.nonzero(tied, as_tuple=False).flatten()
        query, target = r[positions], distance[positions]
        lo = torch.zeros_like(positions)
        hi = chosen[positions].clone()
        while (lo < hi).any():
            mid = (lo + hi) // 2
            at_or_better = (query - table[mid]).abs() <= target
            hi = torch.where(at_or_better, mid, hi)
            lo = torch.where(at_or_better, lo, mid + 1)
        chosen[positions] = lo
    return chosen


def _gamma_gen_gauss(x, block_seg=1e4):
    pshape = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    eps = 1e-7
    # The default-dtype arange followed by .to(x) is intentional and original.
    gamma = torch.arange(0.03, 10 + 0.001, 0.001).to(x)
    table = (torch.lgamma(1. / gamma) + torch.lgamma(3. / gamma) - 2 * torch.lgamma(2. / gamma)).exp()
    if x.device.type != 'cpu' or not torch.isfinite(table).all() or not (table[:-1] > table[1:]).all():
        return _ORIGINAL_GAMMA(x.reshape(*pshape, x.shape[-1]), block_seg=block_seg)
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=True)
    mean_abs = (x - mean).abs().mean(dim=-1, keepdim=True)**2
    rho = var / (mean_abs + eps)
    return gamma[_nearest_descending(rho, table)].reshape(*pshape)


class _ImageFilterCache:
    def __init__(self):
        self.cache = {}
        self.bytes = 0
        self.call_index = 0
        globals_copy = dict(_ORIGINAL_SSIM.__globals__)
        globals_copy['filter2'] = self.filter
        self.cloned_ssim = types.FunctionType(_ORIGINAL_SSIM.__code__, globals_copy,
            _ORIGINAL_SSIM.__name__, _ORIGINAL_SSIM.__defaults__, _ORIGINAL_SSIM.__closure__)
        self.cloned_ssim.__kwdefaults__ = _ORIGINAL_SSIM.__kwdefaults__

    @staticmethod
    def tensor_key(value):
        return (str(value.dtype), str(value.device), tuple(value.shape), tuple(value.stride()),
                hashlib.sha256(value.detach().contiguous().numpy().tobytes()).digest())

    def filter(self, x, window, *args, **kwargs):
        self.call_index += 1
        if (self.call_index > 4 or torch.is_grad_enabled() or x.device.type != 'cpu'
                or x.dtype not in (torch.float32, torch.float64)):
            return _ORIGINAL_FILTER(x, window, *args, **kwargs)
        key = (self.tensor_key(x), self.tensor_key(window), repr(args), repr(sorted(kwargs.items())))
        if key in self.cache:
            return self.cache[key]
        result = _ORIGINAL_FILTER(x, window, *args, **kwargs)
        size = result.numel() * result.element_size()
        if self.bytes + size <= CACHE_MAX_BYTES:
            self.cache[key] = result
            self.bytes += size
        return result

    def ssim(self, *args, **kwargs):
        self.call_index = 0
        result = self.cloned_ssim(*args, **kwargs)
        if self.call_index != 5:
            raise RuntimeError('Pinned SSIM filter-call structure changed')
        return result

    def clear(self):
        self.cache.clear()
        self.bytes = 0


def _global_gsm(*args, **kwargs):
    cache = _ImageFilterCache()
    globals_copy = dict(_ORIGINAL_GSM.__globals__)
    globals_copy['ssim_func'] = cache.ssim
    clone = types.FunctionType(_ORIGINAL_GSM.__code__, globals_copy, _ORIGINAL_GSM.__name__,
                               _ORIGINAL_GSM.__defaults__, _ORIGINAL_GSM.__closure__)
    try:
        return clone(*args, **kwargs)
    finally:
        cache.clear()


def _tree_regression(feat, ldau, rdau, threshold_value, pred_value, best_attri):
    return pred_value.dtype.type(_COMPILED_TREE(feat, ldau, rdau, threshold_value, pred_value, best_attri))


def install_exact_pi_acceleration():
    """Install once in this CPU evaluator process; return protocol provenance."""
    global _COMPILED_TREE, _INSTALLED
    with _LOCK:
        if not _INSTALLED:
            for record in dependency_records():
                if record['sha256'] != _EXPECTED[Path(record['path']).name]:
                    raise RuntimeError('PI acceleration dependency differs from validated source: ' + record['path'])
            if (_nrqm.gamma_gen_gauss is not _ORIGINAL_GAMMA or _nrqm.global_gsm is not _ORIGINAL_GSM
                    or _nrqm.tree_regression is not _ORIGINAL_TREE):
                raise RuntimeError('PI functions were already replaced by a different installer')
            _COMPILED_TREE = njit(fastmath=False, cache=False)(_ORIGINAL_TREE)
            _nrqm.gamma_gen_gauss = _gamma_gen_gauss
            _nrqm.global_gsm = _global_gsm
            _nrqm.tree_regression = _tree_regression
            _INSTALLED = True
        elif (_nrqm.gamma_gen_gauss is not _gamma_gen_gauss or _nrqm.global_gsm is not _global_gsm
              or _nrqm.tree_regression is not _tree_regression):
            raise RuntimeError('Installed PI wrappers were subsequently replaced')
    return acceleration_info()
