"""Fuse a source pair or a manifest of aligned RGB pairs with ObsMend."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from obsmend.core import build_model, to_u8, atomic_json, validate_ddim_steps
from obsmend.inference import native_fusion
from obsmend.postprocess import DEFAULT_PROTOCOL
from obsmend.workflow import FORMATS, load_checkpoint_hashed, select_weights, file_hash


def load_rgb(path):
    """Decode RGB bytes as FP32; normalize after transfer to the compute device."""
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB"), copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1)[None].float()


def source_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest image paths must stay within the dataset directory")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def pairs_from_manifest(root):
    root = Path(root)
    seen = set()
    for line in (root / "manifest.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = str(row.get("id", row.get("sample_id", "")))
        if not sid or Path(sid).name != sid or sid in {".", ".."} or sid in seen:
            raise ValueError(f"Invalid or duplicate sample ID: {sid!r}")
        seen.add(sid)
        if "source_a" in row:
            a, b = row["source_a"], row["source_b"]
        else:
            a, b = [row["files"][key]["path"] for key in ("A", "B")]
        yield sid, source_path(root, a), source_path(root, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/obsmend.pt")
    parser.add_argument("--source-a")
    parser.add_argument("--source-b")
    parser.add_argument("--sample-id", help="Single-pair metadata identifier; does not alter the sampling seed")
    parser.add_argument("--dataset-root", help="Directory containing manifest.jsonl")
    parser.add_argument("--output", required=True, help="PNG filename for one pair; directory for a manifest")
    parser.add_argument("--weights", choices=["auto", "online", "ema"], default="auto")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--disable-detail", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N pairs (0: all)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.dataset_root:
        if args.sample_id is not None:
            parser.error("--sample-id is only available for single-pair inference")
        if args.source_a or args.source_b:
            parser.error("Use --dataset-root or --source-a/--source-b, not both")
        pairs = list(pairs_from_manifest(args.dataset_root))
    else:
        if not args.source_a or not args.source_b:
            parser.error("Provide both source images or --dataset-root")
        if Path(args.output).suffix.lower() != ".png":
            parser.error("Single-pair output must have a .png extension")
        sid = args.sample_id if args.sample_id is not None else Path(args.source_a).stem
        if not sid.strip():
            parser.error("--sample-id cannot be empty")
        pairs = [(sid, Path(args.source_a), Path(args.source_b))]
    if args.cpu_threads < 1 or args.limit < 0:
        parser.error("--cpu-threads must be positive and --limit must be nonnegative")
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise ValueError("No source pairs found")
    validate_ddim_steps(args.steps)
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1 and not args.dataset_root:
        raise ValueError("Distributed inference requires --dataset-root")
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu for CPU inference")
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    checkpoint, digest = load_checkpoint_hashed(args.checkpoint)
    if checkpoint.get("format") not in FORMATS or checkpoint.get("initialization") != "random":
        raise ValueError("Expected an ObsMend training checkpoint")
    kind = args.weights
    if kind == "auto":
        kind = checkpoint.get("weights_kind") or ("ema" if checkpoint.get("ema") else "online")
    model = build_model(checkpoint["config"])
    model.load_state_dict(select_weights(checkpoint, kind), strict=True)
    model.to(device).eval()
    step, stage = checkpoint.get("step"), checkpoint.get("training_stage")
    refine_enabled = stage == "detail" and not args.disable_detail
    del checkpoint
    for sid, ap, bp in pairs[rank::world]:
        output = Path(args.output) / f"{sid}.png" if args.dataset_root else Path(args.output)
        metadata = output.with_suffix(".json")
        if output.resolve() in {ap.resolve(), bp.resolve(), Path(args.checkpoint).resolve()}:
            raise ValueError("Output cannot overwrite a source image or checkpoint")
        if not args.overwrite and (output.exists() or metadata.exists()):
            raise FileExistsError(f"Output already exists: {output}; use --overwrite to replace it")
        a, b = load_rgb(ap).to(device).div(255), load_rgb(bp).to(device).div(255)
        started = time.monotonic()
        fusion = native_fusion(model, a, b, sid, args.steps, args.seed,
                               protocol=DEFAULT_PROTOCOL, refine=refine_enabled)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        if not torch.isfinite(fusion).all():
            raise FloatingPointError(f"Nonfinite output for {sid}")
        result = to_u8(fusion[0])
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp")
        Image.fromarray(result).save(temporary, format="PNG")
        os.replace(temporary, output)
        record = dict(sample_id=sid, checkpoint=Path(args.checkpoint).name,
                      checkpoint_sha256=digest, checkpoint_step=step, training_stage=stage, weights=kind,
                      source_a=dict(file=ap.name, sha256=file_hash(ap)),
                      source_b=dict(file=bp.name, sha256=file_hash(bp)),
                      height=result.shape[0], width=result.shape[1], ddim_steps=args.steps,
                      seed=args.seed, eta=1, protocol=DEFAULT_PROTOCOL,
                      detail_enabled=refine_enabled, seconds=elapsed,
                      device=args.device, input_normalization_device=args.device,
                      sampling_precision=model.sampling_precision)
        atomic_json(metadata, record)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
