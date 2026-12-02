"""Check model construction, selected weights, and small CPU forward/backward."""
import argparse
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from obsmend.core import build_model
from obsmend.workflow import load_checkpoint_hashed, select_weights
from obsmend.losses import DetailObjective
from obsmend.postprocess import source_lf_calibrate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", action="store_true", help="Also check a 32x32 denoising pass and repair gradient")
    parser.add_argument("--output", help="Optional report path; by default results are printed only")
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = []
    for name, stage, trainable in [("backbone.pt", "backbone", 110061691),
                                   ("obsmend.pt", "detail", 2855127)]:
        cp, digest = load_checkpoint_hashed(ROOT / "checkpoints" / name)
        model = build_model(cp["config"])
        model.load_state_dict(select_weights(cp, "online"), strict=True)
        assert cp["training_stage"] == stage
        model.set_training_stage(stage)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == trainable
        record = dict(file=name, sha256=digest, strict_load=True, trainable=trainable,
                      parameters=sum(p.numel() for p in model.parameters()))
        if args.forward and stage == "detail":
            torch.manual_seed(123)
            model.eval()
            a, b, p, gt = [torch.rand(1, 3, 32, 32) for _ in range(4)]
            with torch.no_grad():
                epsilon = model(torch.cat([a * 2 - 1, b * 2 - 1, p * 2 - 1], 1), torch.tensor([400]))
            assert epsilon.shape == a.shape and torch.isfinite(epsilon).all()
            model.detail_head.train()
            details = model(torch.cat([a, b, p], 1), mode="refine", return_details=True)
            settings = json.loads((ROOT / "configs/stage2.json").read_text())
            objective = DetailObjective(settings["detail_loss"])
            losses = objective(source_lf_calibrate(details["output"], a, b), gt, a, b, details=details)
            losses["total"].backward()
            gradients = [parameter.grad for parameter in model.detail_head.parameters() if parameter.grad is not None]
            assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
            assert all(parameter.grad is None for name, parameter in model.named_parameters()
                       if not name.startswith("detail_head."))
            record.update(denoising_forward=True, repair_backward=True, frozen_backbone=True,
                          detail_loss=float(losses["total"].detach()))
        results.append(record)
        del model, cp
        gc.collect()
    report = dict(device="cpu", checks=results, status="passed")
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
