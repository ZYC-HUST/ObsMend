"""Load a checksum-verified copy of the evaluation reference from its publisher.

IVIF_ZOO does not declare a repository license at the pinned revision. Its files
are therefore fetched into a local dependency cache rather than redistributed.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
from urllib.request import Request, urlopen

COMMIT = "042225a8f93a10581fbfb20528f60d7b3e02e5f0"
REPOSITORY = "https://github.com/RollingPlain/IVIF_ZOO"
FILES = {
    "Metric_torch.py": "79dcb4ee46e8fa1ef36574504406a3e75252991b2962e331c4ebf3f84e6f1c4c",
    "Qabf.py": "d462cfee50adb6e86ef0f7b22feadc0282d2884e01714d7088bf0f859897c63d",
    "Nabf.py": "6724a1d0838aeb2f520b416be2a7068014f9d5504c8db1d80f925be0c85af555",
    "ssim.py": "35f16665c2124685d9fdaac54d1fc1eaf619f8c93c7f033cf7a7ffcaabdd2f39",
}


def prepare_reference(directory=None, *, offline=False):
    if directory is None:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        directory = cache / "obsmend" / "IVIF_ZOO" / COMMIT
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected in FILES.items():
        path = directory / filename
        if path.exists():
            content = path.read_bytes()
        else:
            if offline:
                raise FileNotFoundError(f"Missing reference dependency: {filename}; run without --offline first")
            url = f"https://raw.githubusercontent.com/RollingPlain/IVIF_ZOO/{COMMIT}/Metric/{filename}"
            print(f"Downloading pinned evaluation dependency: {filename}", flush=True)
            with urlopen(Request(url, headers={"User-Agent": "ObsMend-evaluation"}), timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise RuntimeError(f"Downloaded dependency checksum mismatch: {filename}")
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                stream.write(content)
                temporary = Path(stream.name)
            temporary.replace(path)
        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f"Reference dependency checksum mismatch: {filename}")
    return directory


def load_reference(directory=None, *, offline=False):
    directory = prepare_reference(directory, offline=offline)
    # The original files use absolute sibling imports. Install them only while
    # loading this isolated module, then restore any pre-existing imports.
    names = ("Qabf", "Nabf", "ssim")
    previous = {name: sys.modules.get(name) for name in names}
    try:
        for name in names:
            spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        path = directory / "Metric_torch.py"
        tree = ast.parse(path.read_bytes(), filename=str(path))
        # This import is unused in the fixed source; avoid requiring sklearn.
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.ImportFrom) and node.module == "sklearn.metrics")]
        reference = types.ModuleType("obsmend_ivif_reference")
        reference.__file__ = str(path)
        exec(compile(tree, str(path), "exec"), reference.__dict__)
    finally:
        for name, original in previous.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    # Compile the original integer histogram loop without changing arithmetic.
    from numba import njit
    reference.Hab = njit(fastmath=False, cache=False)(reference.Hab)
    return reference
