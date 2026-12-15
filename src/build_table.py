"""Step H.3 / I.1: build the per-image table metrics/<method>_<split>.csv from saved outputs.

python -I src/build_table.py --method ridcp --split T --gate G1 --data <lmhaze root> --outputs <outputs root>
Expects <outputs>/<method>/<split>/full/<stem>.png (J) and, for RIDCP, .../full_flip/<stem>.png (f(flip(I)));
for A2CR, .../sigmaD/<stem>_sigmaD.npy. Writes .../weaker/<stem>.png (alpha=0.5 blend).
Metrics are computed on saved PNGs only. T rows reuse PSNR/SSIM/CIEDE of the hazy input from
metrics/train_input_vs_gt.csv (EDA, DEVIATIONS.md #9); LPIPS is computed here.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse

import numpy as np
import pandas as pd

from src import metrics, scores
from src.blend import blend
from src.io import read_rgb, save_png, to_float
from src.runlog import ROOT, RunLog
from src.splits import load_pairs

GATE_FOR = {"T": "G1", "E": "G2"}


def row(i, pairs, data, od, method, cache):
    I_u8 = read_rgb(Path(data) / i)
    G = to_float(read_rgb(Path(data) / pairs[i][1]))
    stem = Path(i).stem
    J_u8 = read_rgb(od / "full" / f"{stem}.png")
    save_png(blend(J_u8, I_u8, 0.5), od / "weaker" / f"{stem}.png")
    I = to_float(I_u8)
    mI = dict(cache[i]) if i in cache else metrics.all_metrics(I, G, with_lpips=False)
    mI["lpips"] = metrics.lpips(I, G)
    r = {"image_id": i, **{f"{k}_none": v for k, v in mI.items()}}
    for a in ("weaker", "full"):
        mY = metrics.all_metrics(to_float(read_rgb(od / a / f"{stem}.png")), G)  # re-read the saved PNG
        h = metrics.harm(mY, mI)
        r.update({f"{k}_{a}": v for k, v in mY.items()})
        r[f"delta_{a}"] = h["delta_psnr"]
        r.update({f"flag_{f}_{a}": h[f"flag_{f}"] for f in ("lpips", "ciede", "ssim")})
    r["s2"] = scores.s2(I)
    if method == "a2cr":
        r["s1"] = scores.s1(np.load(od / "sigmaD" / f"{stem}_sigmaD.npy"))
    else:
        r["s3"] = scores.s3(J_u8, read_rgb(od / "full_flip" / f"{stem}.png"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["a2cr", "ridcp"], required=True)
    ap.add_argument("--split", choices=["T", "E"], required=True)
    ap.add_argument("--gate", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--outputs", required=True)
    a = ap.parse_args()
    if a.gate != GATE_FOR[a.split]:
        sys.exit(f"refused: split {a.split} needs --gate {GATE_FOR[a.split]} (Farhan opens gates)")
    pairs = load_pairs(ROOT / "data/manifest.csv")
    ids = (ROOT / f"data/splits/{a.split}.txt").read_text().split()
    scene = pd.read_csv(ROOT / "data/scenes.csv").set_index("image_id")["scene_id"]
    cache = {}
    eda = ROOT / "metrics/train_input_vs_gt.csv"
    if a.split == "T" and eda.exists():
        cache = pd.read_csv(eda).set_index("image_id")[["psnr", "ssim", "ciede"]].to_dict("index")
    od = Path(a.outputs) / a.method / a.split
    missing = [i for i in ids if not (od / "full" / f"{Path(i).stem}.png").exists()]
    if missing:
        sys.exit(f"STOP: {len(missing)} outputs missing, e.g. {missing[:3]}")
    with RunLog(f"table_{a.method}_{a.split}", inputs=ids) as log:
        # ponytail: sequential loop (~1-2 s/image); multiprocess the CPU metrics if it gets too slow
        rows = [row(i, pairs, a.data, od, a.method, cache) for i in ids]
        df = pd.DataFrame(rows)
        df["scene_id"] = df.image_id.map(scene)
        # haze level = within-scene quintile of PSNR(I,G): 1 = lightest 20% (DEVIATIONS.md #10)
        rk = df.groupby("scene_id")["psnr_none"].rank(ascending=False, method="first")
        df["level"] = np.ceil(5 * rk / df.groupby("scene_id")["psnr_none"].transform("size")).astype(int)
        out = ROOT / f"metrics/{a.method}_{a.split}.csv"
        out.parent.mkdir(exist_ok=True)
        df.to_csv(out, index=False)
        log["rows"] = len(df)
        print(out, len(df), "rows")


if __name__ == "__main__":
    main()
