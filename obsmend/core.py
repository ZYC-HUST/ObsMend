import contextlib
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
UPSTREAM = REPO / 'third_party' / 'Mask-DiFuser'
if not (UPSTREAM / 'Diffusion/model.py').is_file():
    raise ImportError('Missing Mask-DiFuser dependency. Run: python scripts/bootstrap.py')
sys.path.insert(0, str(UPSTREAM))
from obsmend.data import MFIFTriplets
from Diffusion.model import UNet
from Diffusion.diffusion import GaussianDiffusionTrainer, GaussianDiffusionSampler
from obsmend.models import (ContentOnlyUNet, ContentOnlyUNetV01,
                                  ObservationControlledUNetV1, normalize_v1_options)
from obsmend.models.repair import DetailRecoveryUNetV2, normalize_v2_options
from obsmend.postprocess import DEFAULT_PROTOCOL, normalize_sampling_options, process_sample, source_lf_calibrate
from obsmend.sampling import (ContentOnlyDDIMSampler, ObservationControlledDDIMSampler,
                                    validate_ddim_steps)

FULL_ARCHITECTURE = 'mask_difuser_full'
CONTENT_ONLY_ARCHITECTURE = 'content_only_v0'
CONTENT_V01_ARCHITECTURE = 'content_only_v01'
OBSERVATION_V1_ARCHITECTURE = 'observation_control_v1'
DETAIL_V2_ARCHITECTURE = 'detail_recovery_v2'
DETAIL_V3_ARCHITECTURE = 'detail_recovery_v3'
DETAIL_V31_ARCHITECTURE = 'detail_recovery_v31'
STAGED_ARCHITECTURES = (DETAIL_V2_ARCHITECTURE, DETAIL_V3_ARCHITECTURE, DETAIL_V31_ARCHITECTURE)
OBSERVATION_ARCHITECTURES = (OBSERVATION_V1_ARCHITECTURE, *STAGED_ARCHITECTURES)
CONTENT_ARCHITECTURES = (CONTENT_ONLY_ARCHITECTURE, CONTENT_V01_ARCHITECTURE)
ADAPTED_ARCHITECTURES = (*CONTENT_ARCHITECTURES, *OBSERVATION_ARCHITECTURES)


def architecture_name(config):
    # Historical configurations/checkpoints predate this explicit identifier.
    name = config.get('architecture', FULL_ARCHITECTURE)
    if name not in (FULL_ARCHITECTURE, *ADAPTED_ARCHITECTURES):
        raise ValueError(f'Unknown architecture: {name!r}')
    return name


def normalize_model_options(config):
    """Canonical architecture options for construction, metadata and resume guards."""
    if architecture_name(config) in (DETAIL_V3_ARCHITECTURE, DETAIL_V31_ARCHITECTURE):
        from obsmend.models.model import normalize_v3_options, normalize_v31_options
        normalizer = normalize_v3_options if architecture_name(config) == DETAIL_V3_ARCHITECTURE else normalize_v31_options
        return normalizer(config.get('model_options'))
    if architecture_name(config) == DETAIL_V2_ARCHITECTURE:
        return normalize_v2_options(config.get('model_options'))
    if architecture_name(config) == OBSERVATION_V1_ARCHITECTURE:
        return normalize_v1_options(config.get('model_options'))
    options = config.get('model_options', {})
    if options is not None and (not isinstance(options, dict) or options):
        raise ValueError('model_options are only supported by observation_control_v1')
    return {}


def sampler_description(architecture, protocol='official_raw'):
    if architecture in OBSERVATION_ARCHITECTURES:
        implementation = 'official-equivalent DDIM with v1 source-condition/KV cache adapter'
    elif architecture in CONTENT_ARCHITECTURES:
        implementation = 'official-equivalent DDIM with content-only cache adapter'
    else:
        implementation = 'unchanged official MFF DDIM'
    return implementation + ', eta=1, common seed, MFF clipping, min-max normalization; protocol=' + protocol


def read_config(path):
    config = json.loads(Path(path).read_text())
    replacements = {'${PROJECT_ROOT}': str(REPO),
                    '${DATA_ROOT}': os.environ.get('OBSMEND_DATA_ROOT', os.environ.get('MFIF_DATA_ROOT', str(REPO / 'data')))}
    for key in ('output', 'train_root', 'val_root', 'backbone_checkpoint', 'sample_cache'):
        if key in config:
            for token, value in replacements.items():
                config[key] = config[key].replace(token, value)
    return config


def dataset_root():
    return Path(os.environ.get('OBSMEND_DATA_ROOT', os.environ.get('MFIF_DATA_ROOT', str(REPO / 'data'))))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'].cpu())
    if state.get('cuda') is not None:
        torch.cuda.set_rng_state(state['cuda'].cpu())


def build_model(config):
    # Intentionally no pretrained argument or checkpoint lookup here.
    name = architecture_name(config)
    options = normalize_model_options(config)
    model_classes = {FULL_ARCHITECTURE: UNet,
                   CONTENT_ONLY_ARCHITECTURE: ContentOnlyUNet,
                   CONTENT_V01_ARCHITECTURE: ContentOnlyUNetV01,
                   OBSERVATION_V1_ARCHITECTURE: ObservationControlledUNetV1,
                   DETAIL_V2_ARCHITECTURE: DetailRecoveryUNetV2}
    if name in (DETAIL_V3_ARCHITECTURE, DETAIL_V31_ARCHITECTURE):
        from obsmend.models.model import DetailRecoveryUNetV3, DetailRecoveryUNetV31
        model_classes.update({DETAIL_V3_ARCHITECTURE: DetailRecoveryUNetV3,
                              DETAIL_V31_ARCHITECTURE: DetailRecoveryUNetV31})
    model_class = model_classes[name]
    model = model_class(T=1000, ch=128, ch_mult=[1, 2, 3, 4], attn=[2],
                        num_res_blocks=2, dropout=config.get('dropout', 0.1), **options)
    model.architecture = name
    model.sampling_protocol = config.get('sampling_protocol', DEFAULT_PROTOCOL if name in STAGED_ARCHITECTURES else 'official_raw')
    if name in STAGED_ARCHITECTURES:
        model.sampling_precision = config.get('sampling_precision', config.get('precision','bf16'))
    normalize_sampling_options(model.sampling_protocol)
    return model


class Objective(GaussianDiffusionTrainer):
    def __init__(self, model, change_epoch=200):
        super().__init__(model, 1e-4, 0.02, 1000, args=SimpleNamespace(change_epoch=change_epoch))
        self.loss_fn_vgg.requires_grad_(False).eval()

    def forward(self, gt, cond, epoch):
        return [loss.mean() for loss in super().forward(gt, cond, epoch)]


@torch.inference_mode()
def ddim(model, a, b, sample_id, steps=5, seed=3407, raw=False, protocol=None,
         refine=True, return_outputs=False):
    """Sample under an explicit legacy or terminal1/source-LF protocol.

    All modes retain t+1 indexing, MFF clipping and eta=1. `raw` bypasses RGB
    postprocessing so native inference can crop before min-max/refinement/LF.
    Callers doing training preserve RNG around this function's fixed seed draw.
    """
    assert a.shape[0] == 1 and b.shape == a.shape
    name = getattr(model, 'architecture', FULL_ARCHITECTURE)
    protocol = protocol or getattr(model, 'sampling_protocol', 'official_raw')
    options = normalize_sampling_options(protocol)
    if name in OBSERVATION_ARCHITECTURES:
        sampler_class = ObservationControlledDDIMSampler
    else:
        sampler_class = ContentOnlyDDIMSampler if name in CONTENT_ARCHITECTURES else GaussianDiffusionSampler
    kwargs = {'terminal_alpha_one': options['terminal_alpha_one']} if name in ADAPTED_ARCHITECTURES else {}
    if name not in ADAPTED_ARCHITECTURES and options['terminal_alpha_one']:
        raise ValueError('Terminal-alpha correction requires an adapted architecture')
    sampler = sampler_class(model, 1e-4, .02, 1000, **kwargs).to(a.device)
    precision = getattr(model, 'sampling_precision', 'bf16' if a.device.type == 'cuda' else 'fp32')
    autocast = torch.autocast(a.device.type,dtype=torch.bfloat16) if precision == 'bf16' else contextlib.nullcontext()
    with autocast:
        y, _ = sampler(torch.cat([a, b], 1), ddim=True, ddim_step=steps,
                       ddim_eta=1., seed=seed, type='MFF')
    if raw:
        return y
    outputs = process_sample(y, torch.cat([(a+1)/2, (b+1)/2], 1), protocol,
                             model=model if name in STAGED_ARCHITECTURES else None, refine=refine)
    return outputs if return_outputs else outputs['fusion']


def to_u8(tensor):
    return tensor.detach().float().clamp(0, 1).mul(255).round().byte().cpu().permute(1, 2, 0).numpy()


def metrics(pred, gt):
    p, g = pred.astype(np.float32) / 255, gt.astype(np.float32) / 255
    error = p - g
    pg = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
    gg = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    return dict(psnr=float(-10 * np.log10(max(float(np.mean(error**2)), 1e-12))),
                ssim=float(structural_similarity(p, g, channel_axis=2, data_range=1.,
                           gaussian_weights=True, sigma=1.5, win_size=11,
                           use_sample_covariance=False)),
                mae=float(np.abs(error).mean()),
                laplacian_mae=float(np.abs(cv2.Laplacian(pg, cv2.CV_32F) -
                                          cv2.Laplacian(gg, cv2.CV_32F)).mean()))


def preview(path, images, names=('Source A', 'Source B', 'Average', 'Fusion', 'GT')):
    w, h = images[0].shape[1], images[0].shape[0]
    canvas = Image.new('RGB', (w * len(images), h + 24), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (im, name) in enumerate(zip(images, names)):
        canvas.paste(Image.fromarray(im), (i * w, 24))
        draw.text((i * w + 5, 5), name, fill='black')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def monitor_indices(dataset, count, seed):
    # One variant from each content, then deterministic sampling across contents.
    groups = {}
    for i, row in enumerate(dataset.rows):
        content = row['sample_id'].rsplit('_v', 1)[0]
        groups.setdefault(content, []).append(i)
    rng = random.Random(seed)
    selected = [rng.choice(indices) for _, indices in sorted(groups.items())]
    rng.shuffle(selected)
    return selected[:count] if count else list(range(len(dataset)))


@torch.inference_mode()
def evaluate(model, dataset, indices, out_dir, steps=5, seed=3407, previews=8,
             save_outputs=False, rank=0, world=1, protocol=None, refine=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    training = model.training
    model.eval()
    records = []
    device = next(model.parameters()).device
    protocol = protocol or getattr(model, 'sampling_protocol', 'official_raw')
    for position in range(rank, len(indices), world):
        (a, b, gt), sid = dataset[indices[position]]
        outputs = ddim(model, a[None].to(device) * 2 - 1, b[None].to(device) * 2 - 1,
                       sid, steps, seed, protocol=protocol, refine=refine, return_outputs=True)
        pred = outputs['fusion'][0]
        au, bu, gu, pu = [to_u8(x) for x in [a, b, gt, pred]]
        avg = to_u8((a + b) / 2)
        records.append(dict(sample_id=sid, fusion=metrics(pu, gu), average=metrics(avg, gu)))
        records[-1]['preLF'] = metrics(to_u8(outputs['preLF'][0]), gu)
        records[-1]['refined_preLF'] = metrics(to_u8(outputs['refined_preLF'][0]), gu)
        base = source_lf_calibrate(outputs['preLF'],a[None].to(device),b[None].to(device)) if normalize_sampling_options(protocol)['source_lf'] else outputs['preLF']
        records[-1]['backbone_calibrated'] = metrics(to_u8(base[0]),gu)
        pf = outputs['preLF'][0].float().cpu().permute(1, 2, 0).numpy()
        gf = gt.permute(1, 2, 0).numpy()
        lo = cv2.GaussianBlur(pf-gf, (97, 97), 16, borderType=cv2.BORDER_REFLECT_101)
        err = pf-gf
        records[-1]['preLF_diagnostics'] = dict(lf_mae=float(np.abs(lo).mean()),
            hf_mae=float(np.abs(err-lo).mean()), rgb_bias=[float(v) for v in err.mean((0,1))],
            y_bias=float((err * np.array([.299,.587,.114])).sum(2).mean()))
        if save_outputs:
            (out_dir / 'fused').mkdir(exist_ok=True)
            Image.fromarray(pu).save(out_dir / 'fused' / (sid + '.png'))
        if position < previews:
            preview(out_dir / 'previews' / (sid + '.png'), [au, bu, avg, pu, gu])
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, records)
        records = [row for chunk in gathered for row in chunk]
    assert len(records) == len(indices) and len({r['sample_id'] for r in records}) == len(indices)
    summary = {method: {metric: float(np.mean([r[method][metric] for r in records]))
                        for metric in ('psnr', 'ssim', 'mae', 'laplacian_mae')}
               for method in ('fusion', 'average', 'preLF', 'refined_preLF', 'backbone_calibrated')}
    name = getattr(model, 'architecture', FULL_ARCHITECTURE)
    summary.update(count=len(records), ddim_steps=steps, eta=1, seed=seed,
                   architecture=name, sampler=sampler_description(name,protocol),
                   sampling_precision=getattr(model,'sampling_precision','bf16' if device.type=='cuda' else 'fp32'),
                   protocol=protocol, detail_enabled=(name in STAGED_ARCHITECTURES and refine))
    summary['preLF_diagnostics'] = {k: np.mean([r['preLF_diagnostics'][k] for r in records], axis=0).tolist()
                                    for k in ('lf_mae', 'hf_mae', 'rgb_bias', 'y_bias')}
    if name in OBSERVATION_ARCHITECTURES:
        summary['model_options'] = getattr(model, 'v2_options', model.model_options)
    if rank == 0:
        atomic_json(out_dir / 'summary.json', summary)
        with (out_dir / 'per_image.jsonl').open('w') as f:
            for row in sorted(records, key=lambda r: r['sample_id']):
                f.write(json.dumps(row, allow_nan=False) + '\n')
    model.train(training)
    return summary


class ResumeBatchSampler:
    """Deterministic epoch shuffle and rank shard; skip consumed indices before decoding."""
    def __init__(self, size, seed, epoch, rank, world, batch, accumulation, cursor=0):
        generator = torch.Generator().manual_seed(seed + epoch)
        unit = world * batch * accumulation
        usable = size // unit * unit
        order = torch.randperm(size, generator=generator).tolist()[:usable]
        local = order[rank::world]
        self.batches = [local[i:i + batch] for i in range(0, len(local), batch)][cursor:]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
