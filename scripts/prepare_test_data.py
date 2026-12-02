#!/usr/bin/env python3
"""Export a fixed evaluation manifest as pixel-identical, metadata-free RGB PNGs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct

from PIL import Image


DATASET_NAMES = {"WHU-MFI": "MFI-WHU"}
FIELDS = {"A": "source_a", "B": "source_b", "GT": "target"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def png_chunks(path: Path) -> list[str]:
    chunks = []
    with path.open("rb") as handle:
        if handle.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG: {path.name}")
        while True:
            header = handle.read(8)
            if len(header) != 8:
                raise ValueError(f"Truncated PNG: {path.name}")
            size, kind = struct.unpack(">I4s", header)
            chunks.append(kind.decode("ascii"))
            handle.seek(size + 4, 1)
            if kind == b"IEND":
                return chunks


def safe_name(value: object) -> str:
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Dataset and sample identifiers must contain letters, numbers, '_' or '-'.")
    return value


def export_job(args: tuple[dict, Path, Path]) -> tuple[dict, dict]:
    job, output_root, source_root = args
    dataset = safe_name(DATASET_NAMES.get(job["dataset"], job["dataset"]))
    sample_id = safe_name(job.get("name", job.get("id")))
    row = {"id": sample_id, "sample_id": sample_id, "dataset": dataset, "files": {}}
    stats = {"dataset": dataset, "files": 0, "source_bytes": 0, "output_bytes": 0,
             "source_metadata_files": 0, "source_exif_files": 0, "source_modes": []}
    size = None
    for role, field in FIELDS.items():
        record = job.get("files", {}).get(role, {})
        source_value = record.get("path") or job.get(role) or job.get(field)
        if not source_value:
            if role != "GT":
                raise ValueError(f"Missing {role}: {dataset}/{sample_id}")
            continue
        source = Path(source_value)
        if not source.is_absolute():
            source = source_root / source
        original_sha256 = sha256_file(source)
        expected_sha256 = record.get("sha256")
        if expected_sha256 and original_sha256 != expected_sha256:
            raise ValueError(f"Source checksum mismatch: {dataset}/{sample_id}/{role}")
        if record.get("bytes") is not None and source.stat().st_size != record["bytes"]:
            raise ValueError(f"Source byte count mismatch: {dataset}/{sample_id}/{role}")
        with Image.open(source) as image:
            stats["source_metadata_files"] += bool(image.info)
            stats["source_exif_files"] += bool(image.getexif())
            stats["source_modes"].append(image.mode)
            rgb = image.convert("RGB")
            pixels = rgb.tobytes()
            current_size = rgb.size
        if size is not None and size != current_size:
            raise ValueError(f"Pair size mismatch: {dataset}/{sample_id}")
        size = current_size
        if job.get("width") is not None and (job["width"], job["height"]) != size:
            raise ValueError(f"Manifest size mismatch: {dataset}/{sample_id}")
        relative = Path(role) / f"{sample_id}.png"
        destination = output_root / dataset / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        clean = Image.frombytes("RGB", size, pixels)
        clean.save(destination, format="PNG", compress_level=6)
        with Image.open(destination) as exported:
            if exported.mode != "RGB" or exported.size != size or exported.tobytes() != pixels:
                raise ValueError(f"Pixel mismatch: {dataset}/{sample_id}/{role}")
            if exported.info or exported.getexif():
                raise ValueError(f"Metadata remains: {dataset}/{sample_id}/{role}")
        chunks = png_chunks(destination)
        if set(chunks) - {"IHDR", "IDAT", "IEND"}:
            raise ValueError(f"Unexpected PNG chunk: {dataset}/{sample_id}/{role}")
        row[field] = relative.as_posix()
        row["files"][role] = {
            "path": relative.as_posix(), "sha256": sha256_file(destination),
            "source_sha256": original_sha256,
            "rgb_sha256": hashlib.sha256(pixels).hexdigest(),
            "bytes": destination.stat().st_size,
        }
        stats["files"] += 1
        stats["source_bytes"] += source.stat().st_size
        stats["output_bytes"] += destination.stat().st_size
    row["width"], row["height"] = size
    return row, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON with a jobs list of dataset/name/A/B/GT records and optional source hashes.")
    parser.add_argument("--output", type=Path, default=Path("data/test"))
    parser.add_argument("--source-root", type=Path,
                        help="Base directory for relative source paths; defaults to the manifest directory.")
    parser.add_argument("--report", type=Path,
                        help="Optional validation report path, separate from the distributable images.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    jobs = manifest["jobs"]
    keys = [(DATASET_NAMES.get(j["dataset"], j["dataset"]), str(j.get("name", j.get("id")))) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate dataset/sample identifiers")
    counts = Counter(dataset for dataset, _ in keys)
    if manifest.get("counts"):
        expected = {DATASET_NAMES.get(k, k): v for k, v in manifest["counts"].items()}
        if dict(counts) != expected:
            raise ValueError("Manifest dataset counts do not match its jobs")
    rows = defaultdict(list)
    report = {"status": "passed", "source_manifest_sha256": sha256_file(args.manifest),
              "pairs": len(jobs), "datasets": {}, "files": 0,
              "all_source_hashes_verified": all(
                  r.get("sha256") for j in jobs for r in j.get("files", {}).values()),
              "all_rgb_pixels_identical": True, "all_dimensions_identical": True,
              "all_outputs_metadata_free": True, "allowed_png_chunks": ["IHDR", "IDAT", "IEND"],
              "conversion": "Pillow convert('RGB'); no orientation, resize, color-profile transform or enhancement"}
    source_root = args.source_root or args.manifest.parent
    work = ((job, args.output, source_root) for job in jobs)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (row, stats) in enumerate(pool.map(export_job, work), 1):
            dataset = stats.pop("dataset")
            rows[dataset].append(row)
            summary = report["datasets"].setdefault(dataset, {
                "pairs": 0, "files": 0, "source_bytes": 0, "output_bytes": 0,
                "source_metadata_files": 0, "source_exif_files": 0, "source_modes": {}})
            summary["pairs"] += 1
            for mode in stats.pop("source_modes"):
                summary["source_modes"][mode] = summary["source_modes"].get(mode, 0) + 1
            for key, value in stats.items():
                summary[key] += value
            report["files"] += stats["files"]
            if index % 100 == 0 or index == len(jobs):
                print(f"Verified {index}/{len(jobs)} pairs", flush=True)
    for dataset, items in rows.items():
        output_manifest = args.output / dataset / "manifest.jsonl"
        output_manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in items))
        report["datasets"][dataset]["manifest_sha256"] = sha256_file(output_manifest)
    report["output_bytes"] = sum(v["output_bytes"] for v in report["datasets"].values())
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pairs": report["pairs"], "files": report["files"], "counts": dict(counts)}))


if __name__ == "__main__":
    main()
