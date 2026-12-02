#!/usr/bin/env python3
"""Evaluate native-resolution predictions against the paper's fixed protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from obsmend_metrics.engine import ALL_METRICS, GT_METRICS, MetricEngine, PAPER_METRICS
from obsmend_metrics.qy import PROTOCOL as QY_PROTOCOL
from obsmend_metrics.reference import COMMIT, FILES, REPOSITORY


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/test"))
    parser.add_argument("--predictions", type=Path, default=Path("predictions"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--datasets", nargs="+", choices=list(PAPER_METRICS), default=list(PAPER_METRICS))
    parser.add_argument("--device", default="cpu", help="LPIPS device; CPU reproduces the published protocol")
    parser.add_argument("--metrics", choices=("paper", "all"), default="paper")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N pairs per dataset (smoke test)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--reference-dir", type=Path, help="Directory containing the four pinned IVIF_ZOO metric files")
    parser.add_argument("--offline", action="store_true", help="Do not download IVIF_ZOO files; perceptual weights must also be pre-cached")
    parser.add_argument("--skip-perceptual", action="store_true", help="Diagnostic subset without PI/LPIPS; not a full paper evaluation")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.threads < 1:
        parser.error("--threads must be positive")
    return args


def relative_file(root, value):
    if not isinstance(value, str) or Path(value).is_absolute():
        raise ValueError("Manifest paths must be relative strings")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest path leaves the dataset directory")
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {value}")
    return path


def read_manifest(root, dataset):
    path = root / dataset / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    identifiers = [row["id"] for row in rows]
    if not rows or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{dataset}: manifest must be nonempty with unique IDs")
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or key in ("", ".", "..") or "/" in key or "\\" in key:
            raise ValueError("Each manifest ID must be a filename stem")
        if dataset in ("MFI-WHU", "RealMFF") and not row.get("target"):
            raise ValueError(f"{dataset}/{key}: a ground-truth target is required")
    return rows, hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(rows, metric, expected):
    values = [float(row[metric]) for row in rows if row.get(metric) is not None]
    complete = len(values) == expected
    if not values:
        mean, std = None, None
    elif any(math.isinf(value) for value in values):
        mean, std = "inf", None
    else:
        mean, std = float(np.mean(values)), float(np.std(values, ddof=0))
    # Keep incomplete results visible, but never present a partial mean as a
    # full benchmark score. The diagnostic mean is explicitly labeled.
    return {"count": len(values), "expected": expected, "complete": complete,
            "mean": mean if complete else None, "std": std if complete else None,
            "available_mean": mean if not complete else None}


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = MetricEngine(device=args.device, reference_dir=args.reference_dir, offline=args.offline)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    all_rows, summaries, failures, manifests = [], {}, [], {}
    for dataset in args.datasets:
        manifest, digest = read_manifest(args.data_root, dataset)
        manifests[dataset] = {"sha256": digest, "total_pairs": len(manifest)}
        selected = manifest[:args.limit] if args.limit else manifest
        metrics = list(PAPER_METRICS[dataset] if args.metrics == "paper" else ALL_METRICS)
        if dataset in ("Lytro", "MFFW"):
            metrics = [name for name in metrics if name not in GT_METRICS]
        if args.skip_perceptual:
            metrics = [name for name in metrics if name != "PI" and not name.startswith("LPIPS")]
        dataset_rows = []
        for index, record in enumerate(selected, 1):
            key = record["id"]
            root = args.data_root / dataset
            source_a = relative_file(root, record["source_a"])
            source_b = relative_file(root, record["source_b"])
            target = relative_file(root, record["target"]) if record.get("target") else None
            prediction = args.predictions / dataset / f"{key}.png"
            if not prediction.is_file():
                raise FileNotFoundError(f"Missing prediction: {dataset}/{key}.png")
            values, errors = engine.evaluate(source_a, source_b, prediction, target, metrics=metrics)
            row = {"dataset": dataset, "id": key, **values}
            dataset_rows.append(row)
            all_rows.append(row)
            if errors:
                failures.append({"dataset": dataset, "id": key, "errors": errors})
            print(f"[{dataset}] {index}/{len(selected)} {key}" + (f" ({len(errors)} metric errors)" if errors else ""), flush=True)
        summaries[dataset] = {"evaluated_pairs": len(selected), "total_pairs": len(manifest),
            "full_dataset": len(selected) == len(manifest),
            "metrics": {name: distribution(dataset_rows, name, len(selected)) for name in metrics}}
        write_results(output, all_rows, summaries, failures)
    package_versions = {}
    for package in ("torch", "torchvision", "numpy", "scipy", "Pillow", "numba", "lpips", "pyiqa"):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None
    protocol = {
        "version": "obsmend_paper_v1", "metrics": args.metrics,
        "diagnostic_subset": args.skip_perceptual or args.limit is not None,
        "lpips_device": args.device, "statistical_device": "cpu", "pi_device": "cpu",
        "ivif_reference": {"repository": REPOSITORY, "commit": COMMIT, "sha256": FILES},
        "qy": QY_PROTOCOL, "manifest": manifests, "versions": package_versions,
        "inputs": "Native-size saved images; PIL L for source metrics, RGB for GT paper metrics; no resizing or alignment fitting",
        "PI": "pyiqa 0.1.13, PIRM PI, YCbCr, crop_border=4; exact CPU acceleration",
        "LPIPS": "Official LPIPS 0.1 calibrated AlexNet for paper metrics; input RGB [-1,1]; VGG is supplementary",
        "SSIM": "Original pinned IVIF_ZOO implementation, 11x11 sigma1.5 Gaussian valid windows, data_range255; RGB channel mean",
        "PSNR": "Per-image RGB MSE in float64 over [0,1]; -10log10(MSE), then image mean",
        "aggregation": "Per-dataset arithmetic mean and population std; metric errors are null and block a complete score",
        "extended_notes": "CE/TE retain upstream definitions for diagnostics; TE has no generic quality ordering. Source-reference MSE/PSNR/SSIM are not ground-truth scores. Qy is the corrected independent implementation."
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    print(f"Saved per_image.csv, summary.json, summary.csv and protocol.json to {output}")
    return 2 if failures else 0


def write_results(output, rows, summaries, failures):
    fields = ["dataset", "id"] + [name for name in ALL_METRICS if any(name in row for row in rows)]
    with (output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        fields = ["dataset", "metric", "mean", "std", "count", "expected", "complete", "available_mean"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for dataset, summary in summaries.items():
            for metric, stats in summary["metrics"].items():
                writer.writerow({"dataset": dataset, "metric": metric, **stats})
    (output / "errors.json").write_text(json.dumps(failures, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
