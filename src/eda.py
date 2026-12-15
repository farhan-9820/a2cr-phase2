"""EDA (G0, before splits are drawn): dataset structure + train hazy-vs-GT statistics.

python -I src/eda.py --data /kaggle/input/<stage1-output>/lmhaze [--limit N]
Train: pixels of ALL train pairs (DEVIATIONS.md #9). Test: manifest columns + os.stat sizes only; no pixel decode,
no pHash. Writes analysis/eda/*.png, analysis/eda/summary.md, metrics/train_input_vs_gt.csv.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv
import os
from collections import Counter
from multiprocessing import Pool, cpu_count

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from skimage.color import rgb2hsv

from src.io import read_rgb, to_float
from src.metrics import ciede2000, psnr, ssim
from src.phash_groups import contact_sheet
from src.runlog import ROOT, RunLog
from src.splits import group_split, load_pairs

SEED = 0  # deliberately unrelated to seed_T_draw (DEVIATIONS.md #9)
OUT = ROOT / "analysis/eda"
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def stats(x):
    y = x @ LUM
    return float(y.mean()), float(y.std()), float(rgb2hsv(x)[..., 1].mean())


def per_image(job):
    """TRAIN only. -> (row dict, (2,3,256) per-channel uint8 histograms of I and G)."""
    i, gp, data = job
    Iu, Gu = read_rgb(Path(data) / i), read_rgb(Path(data) / gp)
    I, G = to_float(Iu), to_float(Gu)
    r = {"psnr": psnr(I, G), "ssim": ssim(I, G), "ciede": ciede2000(I, G)}  # no S1-S3 scores before G1 (DEVIATIONS.md #9)
    for k, x in [("I", I), ("G", G)]:
        r[f"brightness_{k}"], r[f"contrast_{k}"], r[f"saturation_{k}"] = stats(x)
    h = np.stack([[np.bincount(u[..., c].ravel(), minlength=256) for c in range(3)] for u in (Iu, Gu)])
    return r, h


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root containing train/ and test/ from notebook 01")
    ap.add_argument("--limit", type=int, help="only the first N train images (quick tests)")
    a = ap.parse_args()
    if list((ROOT / "data/splits").glob("*.txt")):
        sys.exit("refused: splits already drawn; EDA must run before notebook 02 (unused images are never inspected)")
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "metrics").mkdir(exist_ok=True)
    man = pd.read_csv(ROOT / "data/manifest.csv")
    man = man[man.role != "archive"]
    pairs = load_pairs(ROOT / "data/manifest.csv")
    train = sorted(i for i, p in pairs.items() if p[0] == "train")[:a.limit]
    test = sorted(i for i, p in pairs.items() if p[0] == "test")
    tp = {i: pairs[i] for i in train}
    with RunLog("eda", seed=SEED, inputs=train) as log:
        md = ["# EDA summary", "", "Train: pixel statistics on all train pairs (before splits). "
              "Test: manifest metadata and file sizes only (no pixels decoded).", ""]
        figs = []

        def fig_done(fig, name, what):
            save(fig, name); figs.append(f"- `{name}`: {what}")

        # 1. structure (manifest + os.stat only, both splits)
        cnt = man.groupby(["split", "role"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4))
        cnt.plot.bar(ax=ax, rot=0)
        ax.set(title="Files per split and role (manifest)", xlabel="split", ylabel="number of files")
        for c in ax.containers:
            ax.bar_label(c, fontsize=8)
        fig_done(fig, "counts_per_split_role.png", "file counts per split and role")
        md.append("- Files per split/role: " + "; ".join(f"{s}: " + ", ".join(f"{r}={n}" for r, n in row.items() if n)
                                                       for s, row in cnt.iterrows()))

        im = man[man.role.isin(["hazy", "gt"])].copy()
        im["res"] = im.width.astype(int).astype(str) + "x" + im.height.astype(int).astype(str) + \
            np.where(im.width > im.height, " landscape", np.where(im.width < im.height, " portrait", " square"))
        res = im.groupby(["res", "split"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4))
        res.plot.bar(ax=ax, rot=0)
        ax.set(title="Resolution / orientation of hazy+GT files (manifest)", xlabel="W x H", ylabel="number of files")
        for c in ax.containers:
            ax.bar_label(c, fontsize=8)
        fig_done(fig, "resolution_orientation.png", "resolution and orientation counts")
        md.append("- Resolutions (hazy+GT): " + "; ".join(f"{s}: " + ", ".join(f"{r}={n}" for r, n in res[s].items() if n)
                                                       for s in res.columns))

        im["mb"] = [os.stat(Path(a.data) / p).st_size / 2**20 for p in im.path]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, s in zip(axs, ["train", "test"]):
            for r in ["hazy", "gt"]:
                ax.hist(im.mb[(im.split == s) & (im.role == r)], bins=50, alpha=0.6, label=r)
            ax.set(title=f"{s}: file size", xlabel="file size (MB)", ylabel="number of files")
            ax.legend()
        fig_done(fig, "file_size_hist.png", "file size histograms, hazy vs GT, per split (os.stat)")
        md.append("- Median file size (MB): " + "; ".join(f"{s} {r} {im.mb[(im.split == s) & (im.role == r)].median():.2f}"
                                                         for s in ["train", "test"] for r in ["hazy", "gt"]))

        gt = im[im.role == "gt"]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, s in zip(axs, ["train", "test"]):
            d = Counter(gt[gt.split == s].sha256.value_counts())
            ax.bar(list(d), list(d.values()))
            ax.set(title=f"{s}: GT files per distinct GT sha256", xlabel="identical GT files", ylabel="distinct GTs")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            md.append(f"- {s}: {len(gt[gt.split == s])} GT files, {gt[gt.split == s].sha256.nunique()} distinct sha256; "
                      f"copies per distinct GT {dict(sorted(d.items()))}")
        fig_done(fig, "gt_duplication.png", "GT duplication (files per distinct GT sha256)")

        scene, _, _ = group_split(tp, "train", a.data)
        sizes = {"train": Counter(scene.values()), "test": Counter(pairs[i][2] for i in test)}
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, s, t in zip(axs, ["train", "test"], ["scenes = sha256 + pHash union-find",
                                                    "scenes = identical GT sha256 only (no pHash, no pixels)"]):
            d = Counter(sizes[s].values())
            ax.bar(list(d), list(d.values()))
            ax.set(title=f"{s}: hazy images per scene\n({t})", xlabel="images in scene", ylabel="number of scenes")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            md.append(f"- {s}: {len(sizes[s])} scenes ({t}); size distribution {dict(sorted(d.items()))}")
        fig_done(fig, "scene_sizes.png", "scene-size histograms (test: GT sha256 only)")

        # 2. per-image train table (pixels: TRAIN only)
        with Pool(cpu_count()) as pool:
            res_ = pool.map(per_image, [(i, tp[i][1], a.data) for i in train], chunksize=4)
        df = pd.DataFrame([{"image_id": i, "gt_path": tp[i][1], "scene_id": scene[i], **r} for i, (r, _) in zip(train, res_)])
        df.to_csv(ROOT / "metrics/train_input_vs_gt.csv", index=False)
        md.append(f"- Train pairs measured: {len(df)} -> metrics/train_input_vs_gt.csv")
        q = lambda c: f"median {df[c].median():.3g} (5-95%: {df[c].quantile(.05):.3g}-{df[c].quantile(.95):.3g})"
        md += [f"- PSNR(I,G) dB: {q('psnr')}", f"- SSIM(I,G): {q('ssim')}", f"- CIEDE2000(I,G): {q('ciede')}"]

        # 3. haze statistics
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        for ax, c, lab in zip(axs, ["psnr", "ssim", "ciede"], ["PSNR (dB)", "SSIM", "CIEDE2000"]):
            ax.hist(df[c], bins=50)
            ax.set(title=f"train: {lab} of hazy vs GT", xlabel=lab, ylabel="number of images")
        fig_done(fig, "input_vs_gt_metrics_hist.png", "PSNR / SSIM / CIEDE2000 of hazy input vs GT (train)")

        fig, axs = plt.subplots(1, 3, figsize=(14, 4.5))
        for ax, c in zip(axs, ["brightness", "contrast", "saturation"]):
            ax.scatter(df[f"{c}_G"], df[f"{c}_I"], s=4, alpha=0.4)
            lo, hi = min(df[f"{c}_G"].min(), df[f"{c}_I"].min()), max(df[f"{c}_G"].max(), df[f"{c}_I"].max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
            ax.set(title=f"train: {c}, hazy vs GT", xlabel=f"{c} of GT", ylabel=f"{c} of hazy")
            ax.legend()
            md.append(f"- Mean {c}: hazy {df[f'{c}_I'].mean():.3f} vs GT {df[f'{c}_G'].mean():.3f}; "
                      f"hazy > GT in {(df[f'{c}_I'] > df[f'{c}_G']).mean():.0%} of images")
        fig_done(fig, "brightness_contrast_saturation.png",
                 "brightness (mean luminance), RMS contrast (std luminance), mean HSV saturation: hazy vs GT")

        sub = np.random.default_rng(SEED).choice(len(train), min(200, len(train)), replace=False)
        H = sum(res_[k][1] for k in sub).astype(np.float64)
        H /= H.sum(axis=2, keepdims=True)
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        for c, (ax, col) in enumerate(zip(axs, ["red", "green", "blue"])):
            ax.plot(H[0, c], color=col, label="hazy")
            ax.plot(H[1, c], color=col, ls="--", alpha=0.6, label="GT")
            ax.set(title=f"{col} channel ({len(sub)} random train pairs)", xlabel="pixel value", ylabel="fraction of pixels")
            ax.legend()
        fig_done(fig, "rgb_hist_hazy_vs_gt.png", f"pooled RGB histograms, hazy vs GT, {len(sub)} random train pairs")

        # 4. within-scene ladder (rank 1 = highest PSNR(I,G) = lightest haze)
        df["n"] = df.groupby("scene_id").image_id.transform("size")
        L = df[df.n >= 2].sort_values(["scene_id", "psnr", "image_id"], ascending=[True, False, True]).copy()
        L["rank"] = L.groupby("scene_id").cumcount() + 1
        for c, lab in [("psnr", "PSNR(I,G) (dB)"), ("contrast_I", "RMS contrast of hazy input")]:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for _, g in L.groupby("scene_id"):
                ax.plot(g["rank"], g[c], color="grey", lw=0.5, alpha=0.3)
            m = L.groupby("rank")[c].median()
            ax.plot(m.index, m.values, "r-o", lw=2, label="median over scenes")
            ax.set(title=f"train: {lab} vs within-scene haze rank\n(rank 1 = lightest haze, by PSNR(I,G))",
                   xlabel="rank within scene", ylabel=lab)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend()
            fig_done(fig, f"ladder_{c}_vs_rank.png", f"{lab} vs within-scene rank ({L.scene_id.nunique()} scenes with >= 2 images)")

        # 5. example scenes: GT, then hazy by PSNR desc
        ks = sorted(df.scene_id.unique())
        pick = [ks[j] for j in np.random.default_rng(SEED).choice(len(ks), min(6, len(ks)), replace=False)]
        rows = []
        for k in pick:
            g = df[df.scene_id == k].sort_values(["psnr", "image_id"], ascending=[False, True])
            rows.append((f"{k}: GT, then hazy\nby PSNR desc " + " ".join(f"{p:.1f}" for p in g.psnr[:8]),
                         [Path(a.data) / g.gt_path.iloc[0]] + [Path(a.data) / i for i in g.image_id[:8]]))
        contact_sheet(rows, OUT / "example_scenes.png")
        figs.append("- `example_scenes.png`: 6 random train scenes (rng seed 0), GT then hazy images by PSNR desc")

        (OUT / "summary.md").write_text("\n".join(md + ["", "## Figures (analysis/eda/)", ""] + figs) + "\n")
        print("\n".join(md))
        log["n_train_images"] = len(df)
        log["n_test_images_metadata_only"] = len(test)


if __name__ == "__main__":
    main()
