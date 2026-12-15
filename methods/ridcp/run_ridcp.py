"""RIDCP inference with our I/O (protocol.yaml image_io). FP32, batch 1, README settings (DEVIATIONS.md #6):
VQWeightDehazeNet(codebook_params=[[64,1024,512]], LQ_stage=True, use_weight=True, weight_alpha=-21.25).
Padding: RIDCP's own test() reflect-pads bottom/right to a multiple of m=32 and crops back (DEVIATIONS.md #7).

python -I methods/ridcp/run_ridcp.py --ridcp /kaggle/working/RIDCP_dehazing --ckpt <dir with 3 .pth> \
    --inputs <dir or list.txt> [--root <prefix for list entries>] --out <dir> [--flip] [--any-size]
Writes <out>/<name>.png (and <out>_flip/<name>.png = f(flip(I)), unflipped, for S3) + a run log.
"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import argparse
import os
import time

import numpy as np
import torch

from src.io import read_rgb, save_png
from src.runlog import RunLog, sha256_file

ALPHA, M = -21.25, 32
CKPTS = ["pretrained_RIDCP.pth", "weight_for_matching_dehazing_Flickr.pth", "pretrained_HQPs.pth"]


def load_net(ridcp, ckpt):
    os.environ["BASICSR_JIT"] = "True"  # JIT-compile the DCNv2 CUDA op instead of `setup.py develop`
    sys.path.insert(0, str(ridcp))
    pm = Path(ridcp) / "pretrained_models"  # arch loads the matching weight from this relative path
    if not pm.exists():
        pm.symlink_to(Path(ckpt).resolve(), target_is_directory=True)
    os.chdir(ridcp)
    from basicsr.archs.dehaze_vq_weight_arch import VQWeightDehazeNet
    net = VQWeightDehazeNet(codebook_params=[[64, 1024, 512]], LQ_stage=True, use_weight=True, weight_alpha=ALPHA)
    sd = torch.load(Path(ckpt) / CKPTS[0], map_location="cpu", weights_only=True)["params"]
    res = net.load_state_dict(sd, strict=False)  # strict=False as upstream; report what didn't match
    return net.cuda().eval().float(), res


def run(net, x):
    t = torch.from_numpy(x).permute(2, 0, 1)[None].float().cuda() / 255.0
    with torch.no_grad():
        y, _ = net.test(t)
    return y[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ridcp", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--any-size", action="store_true", help="smoke test on non-LMHaze images only")
    a = ap.parse_args()
    a.out = Path(a.out).resolve()
    inp = Path(a.inputs)
    paths = sorted(p for p in inp.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if inp.is_dir() \
        else [Path(a.root) / l for l in inp.read_text().split()]
    paths = [p.resolve() for p in paths]
    commit = os.popen(f"git -C {a.ridcp} rev-parse HEAD").read().strip()
    with RunLog(f"ridcp_{a.out.name}", inputs=paths) as log:
        log["ridcp_commit"], log["alpha"], log["use_weight"], log["pad_multiple_m"] = commit, ALPHA, True, M
        log["checkpoints_sha256"] = {c: sha256_file(Path(a.ckpt) / c) for c in CKPTS if (Path(a.ckpt) / c).exists()}
        net, res = load_net(a.ridcp, a.ckpt)
        log["missing_keys"], log["unexpected_keys"] = res.missing_keys, res.unexpected_keys
        print("missing keys:", len(res.missing_keys), "unexpected keys:", len(res.unexpected_keys))
        secs = []
        for p in paths:
            x = read_rgb(p, allowed_hw=None) if a.any_size else read_rgb(p)
            torch.cuda.synchronize(); t0 = time.time()
            save_png(run(net, x), a.out / (p.stem + ".png"))
            if a.flip:
                save_png(run(net, np.ascontiguousarray(x[:, ::-1])), Path(f"{a.out}_flip") / (p.stem + ".png"))
            torch.cuda.synchronize(); secs.append(time.time() - t0)
            print(f"{p.name} {x.shape[1]}x{x.shape[0]} {secs[-1]:.2f}s")
        log["seconds_per_image"] = dict(zip([p.name for p in paths], secs))


if __name__ == "__main__":
    main()
