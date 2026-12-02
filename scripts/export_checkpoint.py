"""Export model tensors and portable architecture metadata for inference."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def export_checkpoint(source, destination, weights="online"):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    stored_kind = checkpoint.get("weights_kind")
    if stored_kind and stored_kind != weights:
        raise ValueError("Requested weight kind is not contained in this snapshot")
    state = checkpoint["ema"]["shadow"] if weights == "ema" and not stored_kind else checkpoint["model"]
    config = {key: checkpoint["config"][key] for key in (
        "architecture", "dropout", "model_options", "sampling_protocol", "sampling_precision"
    ) if key in checkpoint["config"]}
    public = dict(format="mfif-v2-weights", initialization="random",
                  architecture=checkpoint["architecture"], training_stage=checkpoint["training_stage"],
                  weights_kind=weights, step=int(checkpoint["step"]), config=config,
                  model={key: value.detach().cpu().contiguous() for key, value in state.items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(public, destination)
    restored = torch.load(destination, map_location="cpu", weights_only=True)
    assert set(state) == set(restored["model"])
    assert all(torch.equal(state[key], restored["model"][key]) for key in state)
    record = dict(file=destination.name, sha256=sha256(destination), bytes=destination.stat().st_size,
                  training_stage=public["training_stage"], step=public["step"], weights=weights,
                  tensors=len(state), tensor_elements=sum(value.numel() for value in state.values()),
                  tensor_equality_verified=True, optimizer_included=False,
                  metadata_keys=sorted(public), config_keys=sorted(config))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Trusted training checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", choices=["online", "ema"], default="online")
    parser.add_argument("--report", help="Optional export-verification JSON; otherwise print the report only")
    args = parser.parse_args()
    record = export_checkpoint(args.input, args.output, args.weights)
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
