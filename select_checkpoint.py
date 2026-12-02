"""Resumable full-ID validation selection; no test/OOD ranking or saved PNGs."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from obsmend.core import (build_model, MFIFTriplets, evaluate, atomic_json,
                               architecture_name, normalize_model_options, REPO)
from obsmend.workflow import (select_weights, FORMATS, STAGED_NAMES,
                                      load_checkpoint_hashed, file_hash)
from obsmend.postprocess import DEFAULT_PROTOCOL


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def numerical_identity():
    paths = [Path(__file__).resolve(), REPO / 'obsmend/core.py',
             REPO / 'obsmend/data.py', REPO / 'obsmend/postprocess.py',
             REPO / 'obsmend/sampling.py', REPO / 'obsmend/workflow.py']
    paths += sorted((REPO / 'obsmend/models').glob('*.py'))
    paths += sorted((REPO / 'third_party/Mask-DiFuser/Diffusion').glob('*.py'))
    return {str(path.resolve()): file_hash(path) for path in paths}


def protocol_identity(config, seeds, limit=0):
    return dict(architecture=architecture_name(config), model_options=normalize_model_options(config),
        training_stage=config['training_stage'], val_root=str(Path(config['val_root']).resolve()),
        manifest_sha256=file_hash(Path(config['val_root']) / 'manifest.jsonl'),
        ddim_steps=config['ddim_steps'], sampling_protocol=config.get('sampling_protocol', DEFAULT_PROTOCOL),
        sampling_precision=config.get('sampling_precision', config.get('precision', 'bf16')),
        head_evaluation_precision='float32', seeds=list(seeds), limit=limit,
        numerical_sha256=numerical_identity())


def report_valid(directory, identity, expected_ids):
    """None means unfinished; malformed certified outputs are errors."""
    marker = directory / 'COMPLETE.json'
    if not marker.exists():
        return None
    complete = json.loads(marker.read_text())
    if complete.get('identity') != identity or complete.get('status') != 'complete':
        raise ValueError('Candidate evaluation identity mismatch')
    for name in ('summary.json', 'per_image.jsonl'):
        if file_hash(directory / name) != complete['sha256'][name]:
            raise ValueError('Candidate evaluation artifact SHA changed')
    summary = json.loads((directory / 'summary.json').read_text())
    rows = [json.loads(line) for line in (directory / 'per_image.jsonl').read_text().splitlines() if line.strip()]
    if (len(rows) != len(expected_ids) or summary['count'] != len(expected_ids)
            or {row['sample_id'] for row in rows} != set(expected_ids)):
        raise ValueError('Incomplete or duplicate candidate validation images')
    for metric, value in summary['fusion'].items():
        values = [row['fusion'][metric] for row in rows]
        if not all(math.isfinite(v) for v in values) or not math.isclose(
                sum(values) / len(values), value, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError('Candidate validation means differ from per-image scores')
    return summary


def validate_selection_output(output, config=None):
    """Read-only pipeline completion check; does not change selection."""
    output = Path(output)
    marker = json.loads((output / 'COMPLETE.json').read_text())
    result = json.loads((output / 'selection.json').read_text())
    identity = json.loads((output / 'selection_identity.json').read_text())
    if (marker.get('status') != 'complete' or result.get('diagnostic_only')
            or marker['selection_sha256'] != file_hash(output / 'selection.json')
            or marker['identity_sha256'] != json_hash(identity)
            or result['identity_sha256'] != json_hash(identity)):
        raise ValueError('Full-validation selection completion identity mismatch')
    if result['seeds'] != identity['protocol']['seeds']:
        raise ValueError('Selection seed identity differs')
    if config is not None and identity['protocol'] != protocol_identity(config, result['seeds']):
        raise ValueError('Completed selection does not match requested validation configuration')
    if not result['selected'] or result['selected'] not in result['candidates']:
        raise ValueError('Selected checkpoint is missing from evaluated candidates')
    ordered = sorted(result['candidates'], key=lambda row: (-row['fusion']['psnr'], row['step'], row['weights']))
    if result['selected'] != ordered[0]:
        raise ValueError('Selected checkpoint violates validation-only ordering')
    dataset = MFIFTriplets(identity['protocol']['val_root'])
    expected_ids = [row['sample_id'] for row in dataset.rows]
    descriptions = [{key: row[key] for key in ('path', 'sha256', 'weights', 'step')}
                    for row in result['candidates']]
    if sorted(descriptions, key=lambda row: (row['path'], row['weights'])) != sorted(
            identity['candidates'], key=lambda row: (row['path'], row['weights'])):
        raise ValueError('Selection does not cover the locked candidate set')
    for candidate in result['candidates']:
        if file_hash(candidate['path']) != candidate['sha256']:
            raise ValueError('Selected/evaluated checkpoint changed')
        if len(candidate['reports']) != len(result['seeds']) or candidate['seeds'] != result['seeds']:
            raise ValueError('Candidate seed coverage differs')
        for seed, evidence in zip(result['seeds'], candidate['reports']):
            expected_identity = dict(checkpoint_sha256=candidate['sha256'], weights=candidate['weights'],
                seed=seed, protocol_sha256=json_hash(identity['protocol']), samples=len(expected_ids))
            if evidence['identity'] != expected_identity:
                raise ValueError('Candidate report belongs to another checkpoint/seed/protocol')
            report = report_valid(Path(evidence['directory']), evidence['identity'], expected_ids)
            if report is None or file_hash(Path(evidence['directory']) / 'COMPLETE.json') != evidence['complete_sha256']:
                raise ValueError('Selected candidate report is missing or changed')
        for metric, mean in candidate['fusion'].items():
            values = [json.loads((Path(e['directory']) / 'summary.json').read_text())['fusion'][metric]
                      for e in candidate['reports']]
            if not math.isclose(sum(values) / len(values), mean, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError('Selected candidate aggregate differs from seed reports')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[3407])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--limit', type=int, default=0, help='Functional check only; cannot select an official checkpoint')
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or args.limit < 0:
        raise ValueError('Distinct seeds and a nonnegative limit are required')
    rank, world, local = [int(os.environ.get(k, v)) for k, v in [('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)]]
    if args.device == 'cuda':
        torch.cuda.set_device(local)
    device = torch.device('cuda', local) if args.device == 'cuda' else torch.device('cpu')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group('nccl' if args.device == 'cuda' else 'gloo', timeout=dt.timedelta(hours=1))
    root, out = Path(args.run).resolve(), Path(args.output).resolve()
    index_path = root / 'checkpoints/top_candidates.json'
    index_sha = file_hash(index_path)
    candidates = json.loads(index_path.read_text())
    saved_config = json.loads((root / 'config.json').read_text())
    protocol = protocol_identity(saved_config, args.seeds, args.limit)
    if protocol['architecture'] not in STAGED_NAMES or protocol['sampling_protocol'] != DEFAULT_PROTOCOL:
        raise ValueError('Stage selector requires a supported architecture and accepted sampling protocol')
    if protocol['architecture'] != STAGED_NAMES[0] and args.seeds != [3407]:
        raise ValueError('v3/v31 selection uses the single fixed seed3407')
    dataset = MFIFTriplets(saved_config['val_root'])
    indices = list(range(min(args.limit, len(dataset)) if args.limit else len(dataset)))
    expected_ids = [dataset.rows[i]['sample_id'] for i in indices]
    descriptions = []
    for kind, rows in candidates.items():
        if kind not in ('online', 'ema'):
            raise ValueError('Unknown candidate weight kind')
        for row in rows:
            path = (root / row['path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Candidate checkpoint escapes its run directory')
            descriptions.append(dict(path=str(path), sha256=file_hash(path), weights=kind, step=row['step']))
    if not descriptions:
        raise ValueError('No monitor candidates saved')
    identity = dict(version=2, run=str(root), top_candidates_sha256=index_sha,
                    protocol=protocol, candidates=descriptions, no_test_or_ood_selection=True)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        metadata = out / 'selection_identity.json'
        if metadata.exists():
            if json.loads(metadata.read_text()) != identity:
                raise ValueError('Selection directory belongs to another candidate set/protocol')
        else:
            if any(out.iterdir()):
                raise FileExistsError('Uncertified existing selection output; choose a fresh directory')
            atomic_json(metadata, identity)
    if world > 1:
        dist.barrier()
    results = []
    for description in descriptions:
        path = Path(description['path'])
        cp, sha = load_checkpoint_hashed(path)
        config = cp['config']
        if (sha != description['sha256'] or cp.get('format') not in FORMATS
                or cp.get('initialization') != 'random' or cp['step'] != description['step']
                or cp.get('architecture', architecture_name(config)) != protocol['architecture']
                or cp.get('training_stage') != protocol['training_stage']
                or protocol_identity(config, args.seeds, args.limit) != protocol):
            raise ValueError('Candidate checkpoint/architecture/validation protocol mismatch')
        kind = description['weights']
        reports, evidence, model = [], [], None
        for seed in args.seeds:
            directory = out / f'{kind}_{cp["step"]:07d}_{sha[:12]}' / f'seed_{seed}'
            report_identity = dict(checkpoint_sha256=sha, weights=kind, seed=seed,
                                   protocol_sha256=json_hash(protocol), samples=len(indices))
            report = report_valid(directory, report_identity, expected_ids)
            if report is None:
                if model is None:
                    model = build_model(config).to(device).eval()
                    model.load_state_dict(select_weights(cp, kind), strict=True)
                report = evaluate(model, dataset, indices, directory, config['ddim_steps'], seed,
                    rank=rank, world=world, previews=0, save_outputs=False,
                    protocol=DEFAULT_PROTOCOL, refine=cp['training_stage'] == 'detail')
                if rank == 0:
                    atomic_json(directory / 'COMPLETE.json', dict(status='complete', identity=report_identity,
                        sha256={name: file_hash(directory / name) for name in ('summary.json', 'per_image.jsonl')}))
                if world > 1:
                    dist.barrier()
            reports.append(report)
            evidence.append(dict(directory=str(directory), identity=report_identity,
                                 complete_sha256=file_hash(directory / 'COMPLETE.json')))
        results.append(dict(**description, seeds=args.seeds, reports=evidence,
            fusion={metric: float(np.mean([r['fusion'][metric] for r in reports])) for metric in reports[0]['fusion']},
            psnr_seed_std=float(np.std([r['fusion']['psnr'] for r in reports])), samples=len(indices)))
        del cp, model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if file_hash(index_path) != index_sha or any(file_hash(c['path']) != c['sha256'] for c in descriptions):
        raise ValueError('Training candidate set changed during validation selection')
    results.sort(key=lambda row: (-row['fusion']['psnr'], row['step'], row['weights']))
    if rank == 0:
        result = dict(rule='full validation ID mean RGB-u8 PSNR across fixed seeds', protocol=DEFAULT_PROTOCOL,
            architecture=protocol['architecture'], training_stage=protocol['training_stage'], seeds=args.seeds,
            diagnostic_only=bool(args.limit), identity_sha256=json_hash(identity), candidates=results,
            selected=None if args.limit else results[0], test_or_ood_used=False)
        atomic_json(out / 'selection.json', result)
        if not args.limit:
            atomic_json(out / 'COMPLETE.json', dict(status='complete', identity_sha256=json_hash(identity),
                selection_sha256=file_hash(out / 'selection.json'), completed_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
