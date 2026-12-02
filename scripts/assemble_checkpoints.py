"""Reconstruct the exact ObsMend checkpoints from verified binary parts.

Only the Python standard library is required. Every part and the complete
checkpoint are checked against the supplied SHA-256 manifest before an output
file is installed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BLOCK_BYTES = 1024 * 1024


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def contained_file(root, relative):
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Part paths must be relative to the manifest directory")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Part path leaves the manifest directory")
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint part: {relative}")
    return path


def assemble(record, part_root, output_root, *, overwrite=False):
    filename = record["file"]
    if Path(filename).name != filename or not filename.endswith(".pt"):
        raise ValueError("Checkpoint output must be a plain .pt filename")
    output = output_root / filename
    expected_bytes, expected_hash = record["bytes"], record["sha256"]
    if output.exists():
        if output.stat().st_size == expected_bytes and file_hash(output) == expected_hash:
            print(f"Verified existing {filename}: {expected_hash}", flush=True)
            return
        if not overwrite:
            raise FileExistsError(f"{filename} exists but differs from the manifest; use --overwrite to replace it")
    if not record["parts"] or sum(part["bytes"] for part in record["parts"]) != expected_bytes:
        raise ValueError(f"Invalid part sizes for {filename}")
    if len({part["file"] for part in record["parts"]}) != len(record["parts"]):
        raise ValueError(f"Duplicate checkpoint parts for {filename}")
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        full_hash, written = hashlib.sha256(), 0
        with tempfile.NamedTemporaryFile(dir=output_root, prefix=filename + ".", suffix=".tmp", delete=False) as destination:
            temporary = Path(destination.name)
            for part in record["parts"]:
                source = contained_file(part_root, part["file"])
                if source.stat().st_size != part["bytes"]:
                    raise ValueError(f"Part size mismatch: {part['file']}")
                part_hash = hashlib.sha256()
                with source.open("rb") as stream:
                    for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
                        part_hash.update(block)
                        full_hash.update(block)
                        destination.write(block)
                        written += len(block)
                if part_hash.hexdigest() != part["sha256"]:
                    raise ValueError(f"Part SHA-256 mismatch: {part['file']}")
            destination.flush()
            os.fsync(destination.fileno())
        if written != expected_bytes or full_hash.hexdigest() != expected_hash:
            raise ValueError(f"Reconstructed checkpoint checksum mismatch: {filename}")
        if output.exists() and not overwrite:
            raise FileExistsError(f"Output appeared during reconstruction: {filename}")
        os.replace(temporary, output)
        temporary = None
        print(f"Assembled {filename}: {written} bytes, SHA-256 {expected_hash}", flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "checkpoints/parts/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--checkpoint", choices=("backbone", "obsmend"), help="Assemble one checkpoint; default: both")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing checkpoint with a different checksum")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("format") != "obsmend-checkpoint-parts-v1":
        raise ValueError("Unsupported checkpoint-part manifest")
    records = manifest["checkpoints"]
    if {record["file"] for record in records} != {"backbone.pt", "obsmend.pt"} or len(records) != 2:
        raise ValueError("Manifest must contain exactly the two released checkpoints")
    if args.checkpoint:
        records = [record for record in records if record["file"] == args.checkpoint + ".pt"]
    for record in records:
        assemble(record, args.manifest.parent, args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
