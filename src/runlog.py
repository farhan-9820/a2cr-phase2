"""Run log required by brief section 8.2: commit, library versions, hardware, seed, input-list sha256, runtime."""
import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBS = ["numpy", "scipy", "scikit-image", "Pillow", "imagehash", "pandas", "torch", "torchvision", "lpips", "gdown"]


def versions():
    out = {"python": platform.python_version()}
    for lib in LIBS:
        try:
            out[lib] = md.version(lib)
        except md.PackageNotFoundError:
            pass
    return out


def hardware():
    hw = {"platform": platform.platform(), "cpu": platform.processor()}
    try:
        import torch
        if torch.cuda.is_available():
            hw["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return hw


def commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # on Kaggle the code comes from a dataset with the commit written to a file
        f = ROOT / "A2CR_CODE_COMMIT"
        return f.read_text().strip() if f.exists() else "unknown"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_list(items):
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


class RunLog:
    """with RunLog('stage1', seed=..., inputs=[...]) as log: ... ; log['extra'] = ...  -> logs/<name>_<ts>.json"""

    def __init__(self, name, seed=None, inputs=(), log_dir=ROOT / "logs"):
        self.path = Path(log_dir) / f"{name}_{time.strftime('%Y%m%dT%H%M%S')}.json"
        self.rec = {"name": name, "commit": commit(), "versions": versions(), "hardware": hardware(),
                    "seed": seed, "input_list_sha256": sha256_list(sorted(map(str, inputs))) if inputs else None}

    def __setitem__(self, k, v):
        self.rec[k] = v

    def __enter__(self):
        print(json.dumps(self.rec, indent=1))
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.rec["runtime_s"] = round(time.time() - self.t0, 1)
        self.rec["status"] = "error" if exc[0] else "ok"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.rec, indent=1, default=str))
        print("log ->", self.path)
