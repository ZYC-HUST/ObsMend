"""Create stage-two settings from full-validation stage-one selection."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from obsmend.workflow import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, help="Stage-one selection.json")
    parser.add_argument("--template", default=str(ROOT / "configs/stage2.json"))
    parser.add_argument("--output", required=True, help="New configuration JSON")
    parser.add_argument("--run-output", default="${PROJECT_ROOT}/runs/stage2")
    args = parser.parse_args()
    selection = json.loads(Path(args.selection).read_text())
    if selection.get("diagnostic_only") or selection.get("training_stage") != "backbone":
        raise ValueError("Stage two requires a full-validation backbone selection")
    selected = selection.get("selected")
    if not selected or selected.get("weights") not in ("online", "ema"):
        raise ValueError("Missing selected backbone checkpoint")
    checkpoint = Path(selected["path"])
    if file_hash(checkpoint) != selected["sha256"]:
        raise ValueError("Selected checkpoint hash has changed")
    config = json.loads(Path(args.template).read_text())
    config.update(backbone_checkpoint=str(checkpoint.resolve()),
                  backbone_weights=selected["weights"],
                  backbone_checkpoint_sha256=selected["sha256"], output=args.run_output)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
