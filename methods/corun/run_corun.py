"""CORUN+ inference with our I/O (protocol.yaml image_io). FP32, batch 1, inference only.

Mirrors the repo's official validation path (dehazing_options/valid_corun.sh -> Colabator model test()):
  CORUN(depth=4), weights['params_ema'] (strict), RGB input in [0,1], reflect-pad bottom/right to a
  multiple of m=16 (val.window_size), output = net(x)[0] (last stage), clamp [0,1], crop back.
`--bgr` reproduces corun_colabator/simple_test.py, which feeds cv2's BGR order (smoke-test comparison only).

python methods/corun/run_corun.py --corun <repo> --weights <CORUN+.pth> --inputs <dir or list.txt> \
    [--root <prefix>] --out <dir> [--flip] [--any-size] [--bgr]
Writes <out>/<stem>.png and, with --flip, <out>_flip/<stem>.png = f(flip(I)) (unflipped, for S3).
"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.io import read_rgb, save_png
from src.runlog import RunLog, sha256_file

M, DEPTH = 16, 4


def load_net(corun, weights):
    """Imports only the network file. The package __init__s of corun_colabator and basicsr import every
    training module (losses -> pyiqa -> clip, ...), none of which the network uses; empty package stubs
    pointing at the real folders skip them (DEVIATIONS.md #11). The network code itself is unchanged."""
    import types
    for name, sub in [("basicsr", "basicsr_modified/basicsr"), ("basicsr.utils", "basicsr_modified/basicsr/utils"),
                      ("corun_colabator", "corun_colabator"), ("corun_colabator.archs", "corun_colabator/archs")]:
        m = types.ModuleType(name)
        m.__path__ = [str(Path(corun) / sub)]
        sys.modules[name] = m
    from corun_colabator.archs.corun_arch import CORUN
    net = CORUN(depth=DEPTH)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["params_ema"], strict=True)
    return net.cuda().eval().float()


def run(net, x, bgr=False):
    if bgr:
        x = x[..., ::-1]
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().cuda() / 255.0
    h, w = t.shape[2:]
    t = F.pad(t, (0, (M - w % M) % M, 0, (M - h % M) % M), "reflect")
    with torch.no_grad():
        y = net(t)[0][..., :h, :w].clamp(0, 1)
    y = y[0].permute(1, 2, 0).cpu().numpy()
    return y[..., ::-1] if bgr else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corun", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--any-size", action="store_true", help="smoke test on non-LMHaze images only")
    ap.add_argument("--bgr", action="store_true", help="simple_test.py channel order (comparison only)")
    a = ap.parse_args()
    a.out = Path(a.out).resolve()
    inp = Path(a.inputs)
    paths = sorted(p for p in inp.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if inp.is_dir() \
        else [Path(a.root) / l for l in inp.read_text().split()]
    import subprocess
    commit = subprocess.run(["git", "-C", str(a.corun), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with RunLog(f"corun_{a.out.name}", inputs=paths) as log:
        log["corun_commit"], log["pad_multiple_m"], log["depth"], log["channel_order"] = commit, M, DEPTH, "BGR" if a.bgr else "RGB"
        log["weights_sha256"] = sha256_file(a.weights)
        log["gpu_mem_note"] = "fp32, batch 1, full resolution"
        net = load_net(a.corun, a.weights)
        secs = []
        for p in paths:
            x = read_rgb(p, allowed_hw=None) if a.any_size else read_rgb(p)
            torch.cuda.synchronize(); t0 = time.time()
            y = run(net, x, a.bgr)
            torch.cuda.synchronize(); secs.append(time.time() - t0)
            save_png(y, a.out / (p.stem + ".png"))
            if a.flip:
                save_png(run(net, np.ascontiguousarray(x[:, ::-1]), a.bgr), Path(f"{a.out}_flip") / (p.stem + ".png"))
            print(f"{p.name} {x.shape[1]}x{x.shape[0]} {secs[-1]:.2f}s (forward pass only)")
        log["seconds_per_image"] = dict(zip([p.name for p in paths], secs))
        log["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print("peak GPU memory GB:", log.rec["peak_gpu_mem_gb"])


if __name__ == "__main__":
    main()
