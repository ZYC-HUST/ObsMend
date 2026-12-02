"""Two-stage training, checkpoint handling, and online source sampling."""
import hashlib
import json
from pathlib import Path

import torch

from .core import (DETAIL_V2_ARCHITECTURE, OBSERVATION_V1_ARCHITECTURE, architecture_name,
                   normalize_model_options, ddim, rng_state, restore_rng)
from .postprocess import DEFAULT_PROTOCOL, joint_rgb_minmax

FORMATS = ('mfif-scratch-full-v1', 'mfif-scratch-weights-v1',
           'mfif-v2-full', 'mfif-v2-weights')
STAGED_NAMES = (DETAIL_V2_ARCHITECTURE, 'detail_recovery_v3', 'detail_recovery_v31')


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def select_weights(checkpoint, choice='online'):
    if choice not in ('online', 'ema'):
        raise ValueError('weights must be online or ema')
    if checkpoint.get('weights_kind') and checkpoint['weights_kind'] != choice:
        raise ValueError('A weights-only snapshot cannot supply the other weight variant')
    if choice == 'online':
        return checkpoint['model']
    if checkpoint.get('weights_kind') == 'ema':
        return checkpoint['model']
    if checkpoint.get('ema') is None:
        raise ValueError('Checkpoint has no EMA; it cannot be reconstructed retrospectively')
    return checkpoint['ema']['shadow']


def load_checkpoint_hashed(path):
    """Hash and deserialize the same file version, including atomic last.pt updates."""
    # Hold the descriptor across hashing/loading: atomic replacement of last.pt
    # must never pair one version's state with another version's hash.
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
        digest=h.hexdigest()
        f.seek(0)
        checkpoint=torch.load(f,map_location='cpu')
    return checkpoint,digest


def load_own_backbone(model, path, weights='ema'):
    """Explicit stage transition, never an implicit permissive state_dict load."""
    checkpoint,digest=load_checkpoint_hashed(path)
    if checkpoint.get('format') not in FORMATS or checkpoint.get('initialization') != 'random':
        raise ValueError('Stage two requires a checkpoint from our scratch-trained pipeline')
    name = architecture_name(checkpoint['config'])
    if checkpoint.get('architecture', name) != name:
        raise ValueError('Backbone checkpoint architecture metadata mismatch')
    target_name = getattr(model, 'architecture', DETAIL_V2_ARCHITECTURE)
    allowed = ((OBSERVATION_V1_ARCHITECTURE, DETAIL_V2_ARCHITECTURE)
               if target_name == DETAIL_V2_ARCHITECTURE else (target_name,))
    if target_name not in STAGED_NAMES or name not in allowed:
        raise ValueError('Stage transition requires exactly the same architecture; only legacy v1-to-v2 is supported')
    if name in STAGED_NAMES and checkpoint.get('training_stage') != 'backbone':
        raise ValueError('Use --resume for a detail checkpoint; stage transition requires a backbone checkpoint')
    options = normalize_model_options(checkpoint['config'])
    options = options['backbone'] if name in STAGED_NAMES else options
    if options != model.v2_options['backbone']:
        raise ValueError('Stage transition backbone model_options mismatch')
    source = {k: v for k, v in select_weights(checkpoint, weights).items()
              if not k.startswith('detail_head.')}
    expected = {k: v for k, v in model.state_dict().items() if not k.startswith('detail_head.')}
    if set(source) != set(expected) or any(source[k].shape != expected[k].shape for k in source):
        raise ValueError('Stage transition backbone state is not exactly compatible')
    merged = model.state_dict()
    merged.update(source)
    model.load_state_dict(merged, strict=True)
    return dict(path=str(Path(path).resolve()), sha256=digest, weights=weights,
                step=checkpoint['step'], initialization='random', architecture=name,
                config=checkpoint['config'])


def cache_identity(config, source):
    name = architecture_name(config)
    source_name = source.get('architecture', architecture_name(source.get('config', config)))
    allowed = ((OBSERVATION_V1_ARCHITECTURE, DETAIL_V2_ARCHITECTURE)
               if name == DETAIL_V2_ARCHITECTURE else (name,))
    if name not in STAGED_NAMES or source_name not in allowed:
        raise ValueError('Sample source/cache architecture mismatch')
    identity = dict(version=2, source_sha256=source['sha256'], weights=source['weights'],
                backend_policy='cudnn_deterministic_benchmark_off_matmul_tf32_on',
                train_root=str(Path(config['train_root']).resolve()),
                manifest_sha256=file_hash(Path(config['train_root']) / 'manifest.jsonl'),
                protocol=config.get('sampling_protocol', DEFAULT_PROTOCOL),
                ddim_steps=config['ddim_steps'], seeds=config['detail_sample_seeds'],
                precision=config.get('sampling_precision', config.get('precision', 'bf16')),
                device_type=config.get('sample_device_type','cuda'), dtype='float32', value='terminal1_preLF')
    # Preserve the exact historical v2 identity so its existing cache remains
    # readable. New architectures never accept that legacy unversioned layout.
    if name != DETAIL_V2_ARCHITECTURE:
        identity.update(version=3, architecture=name, source_architecture=source_name,
                        backbone_options=normalize_model_options(config)['backbone'])
    return identity


class SampleCache:
    def __init__(self, root, identity):
        self.root = Path(root)
        meta = json.loads((self.root / 'metadata.json').read_text())
        if meta['identity'] != identity:
            raise ValueError('Sample cache does not match backbone, dataset, seeds or sampling protocol')
        if not (self.root / 'COMPLETE.json').exists():
            raise ValueError('Incomplete sample cache')
        self.records = json.loads((self.root / 'index.json').read_text())
        self.identity = identity

    def get(self, sid, seed, device):
        key = f'{sid}:{seed}'
        if key not in self.records:
            raise ValueError(f'Sample missing from cache: {key}')
        p = torch.load(self.root / self.records[key], map_location='cpu')
        if (not isinstance(p, torch.Tensor) or p.ndim != 3 or p.shape[0] != 3
                or p.dtype != torch.float32 or not torch.isfinite(p).all()
                or p.min() < 0 or p.max() > 1):
            raise ValueError(f'Invalid cached preLF tensor: {key}')
        return p.to(device)


def generated_inputs(model, a, b, ids, seeds, step, rank=0, cache=None, steps=5):
    """Actual sampled preLF RGB; no GT input; preserve the caller's training RNG.

    Rotate fixed seeds by update and sample position. Sampling uses eval-mode
    source caches. Clone inference tensors before the trainable head sees them.
    """
    if (a.ndim != 4 or a.shape != b.shape or a.shape[1] != 3 or len(ids) != a.shape[0]
            or a.device != b.device or not seeds or any(type(s) is not int for s in seeds)):
        raise ValueError('Online sampling requires matched RGB source batches/IDs and integer seeds')
    if cache is None and model is None:
        raise ValueError('Online sampling requires an explicit frozen model')
    name = getattr(model, 'architecture', DETAIL_V2_ARCHITECTURE)
    if name not in STAGED_NAMES:
        raise ValueError('Unsupported online sampling architecture')
    if name != DETAIL_V2_ARCHITECTURE:
        if list(seeds) != [3407] or cache is not None:
            raise ValueError('v3/v31 stage two uses online sampling with the single seed3407')
        if any(p.requires_grad for key, p in model.named_parameters() if not key.startswith('detail_head.')):
            raise ValueError('Freeze the backbone before generating stage-two inputs')
        if a.device.type == 'cuda' and getattr(model, 'sampling_precision', None) != 'bf16':
            raise ValueError('v3/v31 CUDA online sampling requires BF16 denoising')
    protocol = getattr(model, 'sampling_protocol', DEFAULT_PROTOCOL)
    if protocol != DEFAULT_PROTOCOL:
        raise ValueError('Stage-two inputs require the terminal1/sourceLF16 numerical protocol')
    state = rng_state()
    modes = [(module, module.training) for module in model.modules()] if model is not None else []
    outputs = []
    try:
        if cache is None:
            model.eval()
        for i, sid in enumerate(ids):
            seed = seeds[(step + rank + i) % len(seeds)]
            if cache is not None:
                p = cache.get(sid, seed, a.device)
                if p.shape != a[i].shape:
                    raise ValueError('Cached image shape differs from source')
            else:
                with torch.no_grad():
                    if name == DETAIL_V2_ARCHITECTURE:
                        p = ddim(model, a[i:i+1]*2-1, b[i:i+1]*2-1, sid, steps, seed,
                                 protocol=protocol, refine=False, return_outputs=True)['preLF'][0]
                    else:
                        raw = ddim(model, a[i:i+1]*2-1, b[i:i+1]*2-1, sid, steps, seed,
                                   protocol=protocol, raw=True, refine=False)
                        p = joint_rgb_minmax(raw)[0]
            # The head needs normal tensors for backward, not inference-mode
            # tensors returned by the frozen sampler. preLF is not LF-corrected.
            with torch.inference_mode(False), torch.no_grad():
                outputs.append(p.detach().float().clone())
    finally:
        for module, training in modes:
            module.training = training
        restore_rng(state)
    return torch.stack(outputs)
