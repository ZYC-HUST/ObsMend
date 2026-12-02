"""Two-stage ObsMend training with DDP, online sampling, and exact resume."""
import argparse
import contextlib
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from obsmend.core import (MFIFTriplets, ResumeBatchSampler, REPO, UPSTREAM,
    read_config, atomic_json, atomic_torch, build_model, evaluate, monitor_indices,
    rng_state, restore_rng, seed_all, normalize_model_options, architecture_name,
    DETAIL_V2_ARCHITECTURE, STAGED_ARCHITECTURES, validate_ddim_steps)
from obsmend.postprocess import DEFAULT_PROTOCOL, source_lf_calibrate
from obsmend.losses import (UpdateLRSchedule, ModelEMA, BackboneObjective,
    DetailObjective, normalize_backbone_loss_options, normalize_detail_loss_options)
from obsmend.workflow import (load_own_backbone, SampleCache, cache_identity,
                                      generated_inputs, file_hash)


def git_revision():
    """Record a revision when available; extracted release archives also work."""
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO,
                            text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def canonical_config(config):
    c = dict(config)
    if architecture_name(c) not in STAGED_ARCHITECTURES:
        raise ValueError('This entry trains staged ObsMend models')
    c['model_options'] = normalize_model_options(c)
    if c.get('initialization', 'random') != 'random' or any(c.get(k) for k in
            ('pretrained', 'pretrained_path', 'weights', 'init_checkpoint')):
        raise ValueError('Only random initialization and explicit own-backbone stage transition are supported')
    c['initialization'] = 'random'
    if c.get('training_stage') not in ('backbone', 'detail'):
        raise ValueError('training_stage must be backbone or detail')
    if c.get('sampling_protocol', DEFAULT_PROTOCOL) != DEFAULT_PROTOCOL:
        raise ValueError('v2 training selects checkpoints with the accepted terminal1/sourceLF16 protocol')
    c['sampling_protocol'] = DEFAULT_PROTOCOL
    c['backbone_loss'] = normalize_backbone_loss_options(c.get('backbone_loss'))
    c['detail_loss'] = normalize_detail_loss_options(c.get('detail_loss'))
    c.setdefault('precision', 'bf16')
    if c['precision'] not in ('bf16', 'fp32'):
        raise ValueError('precision must be bf16 or fp32')
    c.setdefault('sampling_precision',c['precision'])
    if c['sampling_precision'] not in ('bf16','fp32'):
        raise ValueError('sampling_precision must be bf16 or fp32')
    c.setdefault('ema_decay', .999)
    c.setdefault('eval_seeds', [3407])
    c.setdefault('detail_sample_seeds', [3407])
    for key in ('eval_seeds', 'detail_sample_seeds'):
        if not c[key] or len(set(c[key])) != len(c[key]) or any(type(s) is not int for s in c[key]):
            raise ValueError(f'{key} must contain distinct integer seeds')
    for key in ('batch_per_gpu','accumulation','max_steps','log_every','eval_every','checkpoint_every'):
        if type(c.get(key)) is not int or c[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    validate_ddim_steps(c['ddim_steps'])
    if c['training_stage'] == 'detail' and not c.get('backbone_checkpoint'):
        raise ValueError('Detail stage requires explicit backbone_checkpoint from our scratch training')
    if c['training_stage'] == 'backbone' and (c.get('backbone_checkpoint') or c.get('sample_cache')):
        raise ValueError('Backbone stage must start from random initialization')
    c.setdefault('backbone_weights', 'ema')
    c.setdefault('full_eval_every', 10000)
    c.setdefault('snapshot_every', 5000)
    c.setdefault('top_k', 3)
    if c['top_k'] < 1:
        raise ValueError('top_k must be positive')
    return c


def resume_identity(config):
    # Only output location / loader performance knobs may change on exact resume.
    ignored = {'output', 'workers', 'cpu_threads', 'notes'}
    result = {k:v for k,v in config.items() if k not in ignored}
    # Missing disabled options and their explicit defaults are equivalent;
    # enabled changes still fail the exact-resume check.
    result['detail_loss'] = normalize_detail_loss_options(config.get('detail_loss'))
    result['model_options'] = normalize_model_options(config)
    return result


def set_stage_mode(model, stage):
    if stage == 'backbone':
        model.train()
        model.detail_head.eval()
    else:
        model.eval()  # frozen denoiser: dropout off and condition cache enabled
        model.detail_head.train()


@torch.no_grad()
def readonly_grad_norm(parameters):
    """Inspect the global L2 norm in FP64 without touching any gradient.

    clip_grad_norm_(..., inf) can overflow its FP32 reduction, then multiply
    otherwise finite gradients by inf/inf. No clipping was intended here.
    NaN/Inf gradient elements still produce a nonfinite norm and fail below.
    """
    norms=[];result_device=None
    for parameter in parameters:
        if result_device is None:result_device=parameter.device
        gradient=parameter.grad
        if gradient is None:continue
        if gradient.layout!=torch.strided or not gradient.is_floating_point():
            raise TypeError('Expected dense real floating-point gradients')
        norms.append(torch.linalg.vector_norm(gradient.detach(),ord=2,dtype=torch.float64).to(result_device))
    if not norms:return torch.zeros((),dtype=torch.float64,device=result_device)
    return torch.linalg.vector_norm(torch.stack(norms),ord=2)


def _diagnostic_scalar(value):
    value=float(value.detach().item()) if torch.is_tensor(value) else float(value)
    return value if math.isfinite(value) else ('nan' if math.isnan(value) else ('+inf' if value>0 else '-inf'))


@torch.no_grad()
def write_nonfinite_diagnostics(output,model,*,rank,update,previous_step,epoch,
                                cursor_start,cursor_end,update_rng,ids_by_micro,
                                micro_losses,losses,grad_norm,config):
    """Write bounded failure-only evidence; never replace a valid checkpoint.

    Each rank stores its pre-update RNG, four (configured accumulation) ID
    batches, scalar losses and at most 32 bad-gradient examples. Rank zero also
    saves model weights at the last completed update, without optimizer/EMA.
    The model-only diagnostic has a distinct format and cannot be resumed as
    a training checkpoint. No parameter gradients or image tensors are saved.
    """
    directory=Path(output)/'failures'/f'update_{update:07d}'
    stem=f'rank_{rank:03d}_{time.time_ns()}'
    summary=dict(format='mfif-nonfinite-rank-v1',rank=rank,update=update,
        previous_completed_step=previous_step,epoch=epoch,
        cursor_start=cursor_start,cursor_end=cursor_end,
        microbatch_ids=[list(ids) for ids in ids_by_micro],
        losses={k:_diagnostic_scalar(v) for k,v in losses.items()},
        microbatch_losses=[{k:_diagnostic_scalar(v) for k,v in row.items()} for row in micro_losses],
        gradient_norm_fp64=_diagnostic_scalar(grad_norm),
        bad_gradient_tensors=0,bad_gradient_elements=0,bad_gradient_examples=[],
        bad_gradient_examples_limit=32,finite_gradient_abs_max=0.,
        architecture=architecture_name(config),training_stage=config['training_stage'],
        time_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    for name,parameter in model.named_parameters():
        gradient=parameter.grad
        if gradient is None:continue
        value=gradient.detach();finite=torch.isfinite(value)
        count=int((~finite).sum().item())
        finite_max=float(torch.where(finite,value.abs(),0).amax().item()) if value.numel() else 0.
        summary['finite_gradient_abs_max']=max(summary['finite_gradient_abs_max'],finite_max)
        if count:
            summary['bad_gradient_tensors']+=1;summary['bad_gradient_elements']+=count
            if len(summary['bad_gradient_examples'])<summary['bad_gradient_examples_limit']:
                summary['bad_gradient_examples'].append(dict(name=name,shape=list(value.shape),
                    nan=int(torch.isnan(value).sum().item()),positive_inf=int(torch.isposinf(value).sum().item()),
                    negative_inf=int(torch.isneginf(value).sum().item()),finite_abs_max=finite_max))
    paths=dict(rank_state=str(directory/(stem+'.pt')),summary=str(directory/(stem+'.json')))
    if rank==0:paths['model']=str(directory/(stem+'_model.pt'))
    summary['paths']=paths
    atomic_torch(paths['rank_state'],dict(**summary,rng_at_update_start=update_rng))
    if rank==0:
        atomic_torch(paths['model'],dict(format='mfif-nonfinite-model-v1',
            architecture=summary['architecture'],training_stage=summary['training_stage'],
            state_step=previous_step,failure_update=update,config=config,
            model={key:value.detach().cpu() for key,value in model.state_dict().items()}))
    atomic_json(paths['summary'],summary)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--resume')
    p.add_argument('--stop-after', type=int)
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    args = p.parse_args()
    c = canonical_config(read_config(args.config))
    c['sample_device_type'] = args.device
    rank, world, local = [int(os.environ.get(k, v)) for k,v in [('RANK',0),('WORLD_SIZE',1),('LOCAL_RANK',0)]]
    if world != c.get('expected_world_size', world):
        raise ValueError(f'Expected {c["expected_world_size"]} ranks, got {world}')
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        if checkpoint.get('format') != 'mfif-v2-full' or checkpoint.get('initialization') != 'random':
            raise ValueError('Resume requires a complete v2 checkpoint')
        if (checkpoint.get('architecture') != architecture_name(c)
                or checkpoint.get('training_stage') != c['training_stage']):
            raise ValueError('Resume architecture/stage metadata differs from its requested config')
        if checkpoint['world_size'] != world or resume_identity(checkpoint['config']) != resume_identity(c):
            raise ValueError('Resume configuration/world-size mismatch; use a separately designed experiment')
    out = Path(c['output'])
    fresh_output = not (out/'config.json').exists()
    batch_fork = checkpoint.get('batch_fork') if checkpoint else None
    if rank == 0 and (out/'config.json').exists() and not args.resume:
        raise FileExistsError(f'{out} already contains a run')
    torch.set_num_threads(c.get('cpu_threads',2))
    if args.device == 'cuda':
        torch.cuda.set_device(local)
    device = torch.device('cuda',local) if args.device == 'cuda' else torch.device('cpu')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group('nccl' if args.device == 'cuda' else 'gloo', timeout=dt.timedelta(minutes=60))
    seed_all(c['seed'])
    model = build_model(c).to(device)
    source = checkpoint.get('backbone_source') if checkpoint else None
    if c['training_stage'] == 'detail' and not checkpoint:
        source = load_own_backbone(model,c['backbone_checkpoint'],c['backbone_weights'])
    if c.get('backbone_checkpoint_sha256') and (not source
            or source.get('sha256') != c['backbone_checkpoint_sha256']):
        raise ValueError('Frozen backbone SHA differs from the complete-validation selection lock')
    model.set_training_stage(c['training_stage'])
    if checkpoint:
        model.load_state_dict(checkpoint['model'],strict=True)
    wrapped = DDP(model, device_ids=[local] if args.device=='cuda' else None,
                  gradient_as_bucket_view=True,broadcast_buffers=False) if world>1 else model
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=c['lr_schedule']['start_lr'],weight_decay=1e-4)
    scheduler = UpdateLRSchedule(optimizer,total_updates=c['max_steps'],**c['lr_schedule'])
    ema = ModelEMA(model,decay=c['ema_decay'])
    objective = (BackboneObjective(wrapped,c['backbone_loss']) if c['training_stage']=='backbone'
                 else DetailObjective(c['detail_loss'])).to(device)
    train = MFIFTriplets(c['train_root'])
    manifest_hash = file_hash(Path(c['train_root'])/'manifest.jsonl')
    val_hash = file_hash(Path(c['val_root'])/'manifest.jsonl')
    if checkpoint and checkpoint['data_hashes'] != {'train':manifest_hash,'val':val_hash}:
        raise ValueError('Dataset manifests changed since checkpoint')
    train_indices = list(range(len(train)))
    if c.get('train_limit'):
        train_indices = torch.randperm(len(train),generator=torch.Generator().manual_seed(c['seed']+99))[:c['train_limit']].tolist()
    selected_ids = [train.rows[i]['sample_id'] for i in train_indices]
    train = Subset(train,train_indices)
    val = MFIFTriplets(c['val_root'])
    monitor = monitor_indices(val,c['monitor_count'],c['eval_seeds'][0])
    cache = SampleCache(c['sample_cache'],cache_identity(c,source)) if c.get('sample_cache') else None
    if cache:
        missing = [f'{sid}:{s}' for sid in selected_ids for s in c['detail_sample_seeds'] if f'{sid}:{s}' not in cache.records]
        if missing:
            raise ValueError(f'Cache missing {len(missing)} required training samples')
    batch,accum = c['batch_per_gpu'],c['accumulation']
    if len(train)<world*batch*accum:
        raise ValueError('Training subset is smaller than one effective batch')
    step=epoch=cursor=0
    training_seconds=0.
    top = {'online':[], 'ema':[]}
    seed_all(c['seed']+rank*100003+1)
    if checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        ema.load_state_dict(checkpoint['ema'])
        step,epoch,cursor=[checkpoint[k] for k in ('step','epoch','cursor')]
        if ema.num_updates != step or scheduler.last_update != step:
            raise ValueError('Resume optimizer/LR/EMA update counts disagree')
        training_seconds=checkpoint['training_seconds']
        top=checkpoint['top_candidates']
        restore_rng(checkpoint['rng_by_rank'][rank])
        del checkpoint
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        atomic_json(out/'config.json',c)
        if fresh_output:
            shutil.copytree(REPO/'obsmend',out/'code/obsmend',ignore=shutil.ignore_patterns('__pycache__'))
            for name in ('train.py', 'select_checkpoint.py', 'infer.py'):
                if (REPO/name).exists(): shutil.copy2(REPO/name,out/'code'/name)
            shutil.copytree(UPSTREAM/'Diffusion',out/'code/third_party/Mask-DiFuser/Diffusion',ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copytree(UPSTREAM/'loss',out/'code/third_party/Mask-DiFuser/loss',ignore=shutil.ignore_patterns('__pycache__'))
            atomic_json(out/'train_samples.json',selected_ids)
            atomic_json(out/'monitor_samples.json',[val.rows[i]['sample_id'] for i in monitor])
            atomic_json(out/'provenance.json',dict(initialization='random',official_weights_loaded=False,
                resumed=bool(args.resume),resume_checkpoint=str(Path(args.resume).resolve()) if args.resume else None,
                batch_fork=batch_fork,
                training_stage=c['training_stage'],backbone_source=source,
                parameters=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                git_commit=git_revision(),
                code_hashes={str(p.relative_to(REPO)):file_hash(p) for p in [
                    *[REPO/name for name in ('train.py', 'select_checkpoint.py', 'infer.py')],
                    *sorted((REPO/'obsmend').rglob('*.py'))]},
                data_hashes={'train':manifest_hash,'val':val_hash},effective_batch=world*batch*accum,
                torch=torch.__version__,world_size=world,device=args.device,sampling_protocol=DEFAULT_PROTOCOL,
                sample_cache_identity=cache.identity if cache else None))
    if world>1: dist.barrier()
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def event(record):
        if rank==0:
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            print(json.dumps(record,allow_nan=False),flush=True)
    def weights_payload(kind,validation=None):
        return dict(format='mfif-v2-weights',initialization='random',architecture=architecture_name(c),
            training_stage=c['training_stage'],weights_kind=kind,model=model.state_dict(),step=step,
            config=c,validation=validation,backbone_source=source,batch_fork=batch_fork)
    def save(reason):
        states=[rng_state()]
        if world>1:
            states=[None]*world;dist.all_gather_object(states,rng_state())
        if rank==0:
            atomic_torch(out/'checkpoints/last.pt',dict(format='mfif-v2-full',initialization='random',
                architecture=architecture_name(c),training_stage=c['training_stage'],
                model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                ema=ema.state_dict(),step=step,epoch=epoch,cursor=cursor,config=c,world_size=world,
                rng_by_rank=states,training_seconds=training_seconds,top_candidates=top,
                data_hashes={'train':manifest_hash,'val':val_hash},backbone_source=source,
                batch_fork=batch_fork,reason=reason))
            atomic_json(out/'checkpoints/last.json',dict(step=step,epoch=epoch,cursor=cursor,reason=reason))
        if world>1:dist.barrier()
    def validation(full=False):
        state=rng_state()
        try:
            seeds=c['eval_seeds'][:1] if full else c['eval_seeds']
            splits={'val':list(range(len(val)))} if full else {'monitor':monitor}
            datasets={'val':val,'monitor':val}
            if full:
                for name in ('ood_disk','ood_wide'):
                    ds=MFIFTriplets(Path(c['val_root'])/name)
                    datasets[name]=ds;splits[name]=list(range(len(ds)))
            for kind in ('online','ema'):
                scope=ema.apply(model) if kind=='ema' else contextlib.nullcontext()
                with scope:
                    model.eval()
                    for split,indices in splits.items():
                        reports=[evaluate(model,datasets[split],indices,
                            out/f'validation/{"full" if full else "monitor"}/step_{step:07d}/{kind}/{split}/seed_{seed}',
                            c['ddim_steps'],seed,previews=0,rank=rank,world=world,protocol=DEFAULT_PROTOCOL,
                            refine=c['training_stage']=='detail') for seed in seeds]
                        summary={k:float(np.mean([r['fusion'][k] for r in reports])) for k in reports[0]['fusion']}
                        event(dict(event='validation',step=step,weights=kind,split=split,seeds=seeds,
                                   fusion=summary,psnr_seed_std=float(np.std([r['fusion']['psnr'] for r in reports]))))
                        if split=='monitor' and step>0:
                            score=summary['psnr'];path=f'checkpoints/top_{kind}_{step:07d}.pt'
                            candidates=[r for r in top[kind] if r['step']!=step]+[dict(step=step,score=score,path=path)]
                            candidates=sorted(candidates,key=lambda r:(-r['score'],r['step']))[:c['top_k']]
                            if rank==0:
                                if any(r['step']==step for r in candidates):
                                    atomic_torch(out/path,weights_payload(kind,dict(fusion=summary,seeds=seeds)))
                                for r in top[kind]:
                                    if r['path'] not in {t['path'] for t in candidates}:
                                        (out/r['path']).unlink(missing_ok=True)
                            top[kind]=candidates
            if rank==0:atomic_json(out/'checkpoints/top_candidates.json',top)
        finally:
            restore_rng(state);set_stage_mode(model,c['training_stage'])
        if world>1:dist.barrier()
    event(dict(event='started',step=step,training_stage=c['training_stage'],world=world,device=args.device,
               resumed=bool(args.resume),batch_per_gpu=batch,accumulation=accum,
               cursor=cursor,epoch=epoch,ema_updates=ema.num_updates,batch_fork=batch_fork))
    if step == 0 and not args.resume and architecture_name(c) != DETAIL_V2_ARCHITECTURE:
        # Save a recoverable state before the first update.
        save('initial')
    if step==0 and c.get('initial_eval',True):validation()
    last_validation=-1
    while step<c['max_steps']:
        bs=ResumeBatchSampler(len(train),c['seed'],epoch,rank,world,batch,accum,cursor)
        if not len(bs):epoch+=1;cursor=0;continue
        loader=DataLoader(train,batch_sampler=bs,num_workers=c.get('workers',2),pin_memory=args.device=='cuda',
            generator=torch.Generator().manual_seed(c['seed']+epoch))
        iterator=iter(loader)
        for _ in range(len(bs)//accum):
            start=time.monotonic();optimizer.zero_grad(set_to_none=True)
            update=step+1;scheduler.set_update(update)
            lr=optimizer.param_groups[0]['lr'];logs={};t_diagnostics={}
            update_rng=rng_state();cursor_start=cursor;ids_by_micro=[];micro_losses=[]
            set_stage_mode(model,c['training_stage'])
            for micro in range(accum):
                images,ids=next(iterator);a,b,gt=[x.to(device,non_blocking=True) for x in images]
                ids_by_micro.append(list(ids))
                if c['training_stage']=='detail':
                    inputs=generated_inputs(model,a,b,ids,c['detail_sample_seeds'],step,rank,cache,c['ddim_steps'])
                sync=wrapped.no_sync() if world>1 and micro+1<accum else contextlib.nullcontext()
                amp=torch.autocast(device.type,dtype=torch.bfloat16) if c['precision']=='bf16' else contextlib.nullcontext()
                with sync:
                    with amp:
                        if c['training_stage']=='backbone':
                            losses=objective(gt*2-1,torch.cat([a,b],1)*2-1,update,
                                             diagnostics=(update%c['log_every']==0))
                        else:
                            details=wrapped(torch.cat([a,b,inputs],1),mode='refine',return_details=True)
                            pred=source_lf_calibrate(details['output'],a,b)
                            losses=objective(pred,gt,a,b,details=details)
                        loss=losses['total']/accum
                    # Restrict autocast to the forward pass and keep DDP no_sync
                    # around both passes for gradient accumulation.
                    loss.backward()
                for k,v in losses.items():
                    if torch.is_tensor(v) and v.numel()==1:logs[k]=logs.get(k,0.)+v.detach().float()/accum
                micro_losses.append({k:v.detach() for k,v in losses.items() if torch.is_tensor(v) and v.numel()==1})
                if losses.get('t_buckets') is not None:
                    for bucket,stats in losses['t_buckets'].items():
                        dest=t_diagnostics.setdefault(bucket,{})
                        for key,value in stats.items():dest[key]=dest.get(key,0.)+value
                cursor+=1
            if t_diagnostics:
                slots=[(bucket,key) for bucket in sorted(t_diagnostics) for key in sorted(t_diagnostics[bucket])]
                stats=torch.tensor([t_diagnostics[b][k] for b,k in slots],dtype=torch.float64,device=device)
                if world>1:dist.all_reduce(stats)
                for (b,k),v in zip(slots,stats.tolist()):t_diagnostics[b][k]=v
                event(dict(event='t_diagnostics',step=update,scope='all_ranks_all_microbatches',buckets=t_diagnostics))
            grad=readonly_grad_norm(p for p in model.parameters() if p.requires_grad)
            finite=torch.tensor(int(torch.isfinite(grad).item() and all(torch.isfinite(v).item() for v in logs.values())),device=device)
            if world>1:dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            if not finite.item():
                try:
                    paths=write_nonfinite_diagnostics(out,model,rank=rank,update=update,previous_step=step,
                        epoch=epoch,cursor_start=cursor_start,cursor_end=cursor,update_rng=update_rng,
                        ids_by_micro=ids_by_micro,micro_losses=micro_losses,losses=logs,grad_norm=grad,config=c)
                    print(json.dumps(dict(event='nonfinite_diagnostics',rank=rank,update=update,paths=paths)),flush=True)
                except Exception as error:
                    # Diagnostic I/O must not conceal the original numerical failure.
                    print(f'Rank {rank}: nonfinite diagnostic write failed: {error!r}',flush=True)
                if world>1:dist.barrier()
                raise FloatingPointError(f'Nonfinite loss/gradient at update {update}; previous checkpoint retained')
            optimizer.step();ema.update(model);step=update
            if device.type=='cuda':torch.cuda.synchronize(device)
            elapsed=time.monotonic()-start;training_seconds+=elapsed
            if step%c['log_every']==0 or step<=3:
                keys=sorted(logs);values=torch.stack([logs[k].double() for k in keys]+[grad])
                if world>1:dist.all_reduce(values);values/=world
                record=dict(event='train',step=step,epoch=epoch,cursor=cursor,lr=lr,
                    seconds_per_step=elapsed,losses=dict(zip(keys,values[:-1].tolist())),grad_norm=values[-1].item(),
                    ema_updates=ema.num_updates if hasattr(ema,'num_updates') else ema.state_dict().get('num_updates'),
                    samples_seen=step*batch*world*accum,training_stage=c['training_stage'])
                if device.type=='cuda':record.update(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                                                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                event(record)
                if rank==0:atomic_json(out/'status.json',record)
            if step%c['eval_every']==0:validation();last_validation=step
            if c['full_eval_every'] and step%c['full_eval_every']==0:validation(full=True)
            if c['snapshot_every'] and step%c['snapshot_every']==0 and rank==0:
                atomic_torch(out/f'checkpoints/snapshot_online_{step:07d}.pt',weights_payload('online'))
                with ema.apply(model):atomic_torch(out/f'checkpoints/snapshot_ema_{step:07d}.pt',weights_payload('ema'))
            should_stop=torch.tensor(int(bool(stopped or (args.stop_after is not None and step>=args.stop_after))),device=device)
            if world>1:dist.all_reduce(should_stop,op=dist.ReduceOp.MAX)
            stopped=bool(should_stop.item())
            if step%c['checkpoint_every']==0:save('periodic')
            if stopped or step>=c['max_steps']:break
        del iterator,loader
        if stopped or step>=c['max_steps']:break
        epoch+=1;cursor=0
    if last_validation!=step and c.get('final_monitor',True):validation()
    if step>=c['max_steps'] and c.get('final_full_validation',True):validation(full=True)
    save('requested_stop' if stopped and step<c['max_steps'] else 'max_steps')
    if rank==0:
        atomic_json(out/'completion.json',dict(status='stopped' if step<c['max_steps'] else 'training_finished',step=step,
            training_stage=c['training_stage'],training_seconds=training_seconds,
            selection='monitor candidates only; run select_checkpoint.py on full validation before final test'))
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
