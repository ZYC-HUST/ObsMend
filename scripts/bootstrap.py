"""Fetch the pinned upstream dependency without redistributing its source."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/Linfeng-Tang/Mask-DiFuser.git"
COMMIT = "9574766fe0ed96c2b8be3b1a63e6998c0a08b768"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Replace the local dependency checkout")
    args = parser.parse_args()
    target = ROOT / "third_party/Mask-DiFuser"
    if target.exists() and not args.force:
        raise FileExistsError(f"{target} exists; use --force to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        checkout = Path(temporary) / "source"
        subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "fetch", "--depth=1", URL, COMMIT], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"], check=True)
        actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if actual != COMMIT:
            raise RuntimeError("Upstream commit verification failed")
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(checkout), target)
    print(f"Installed Mask-DiFuser dependency at {COMMIT}")


if __name__ == "__main__":
    main()
