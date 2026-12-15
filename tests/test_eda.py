"""End-to-end check of src/eda.py on a synthetic tree (tests/test_splits.build); test images are made unreadable
(chmod 000) so any pixel read of the test split fails. python -I tests/test_eda.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import os
import shutil
import subprocess
import tempfile

import numpy as np

import tests.test_splits as ts
from src.runlog import ROOT

ts.N_TRAIN, ts.N_TEST = 30, 4
FIGS = ["counts_per_split_role", "resolution_orientation", "file_size_hist", "gt_duplication", "scene_sizes",
        "input_vs_gt_metrics_hist", "brightness_contrast_saturation", "rgb_hist_hazy_vs_gt",
        "ladder_psnr_vs_rank", "ladder_contrast_I_vs_rank", "example_scenes"]


def main():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        repo = t / "repo"
        shutil.copytree(ROOT, repo, ignore=shutil.ignore_patterns("data", "logs", ".git", "notebooks", "analysis", "metrics"))
        (repo / "data").mkdir()
        rows, _ = ts.build(t / "lmhaze", np.random.default_rng(1))
        with open(repo / "data/manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        locked = sorted((t / "lmhaze/test").rglob("*.png"))
        for p in locked:
            p.chmod(0)
        try:
            assert locked and all(not os.access(p, os.R_OK) for p in locked)  # reads really fail
            subprocess.run([sys.executable, "-I", str(repo / "src/eda.py"), "--data", str(t / "lmhaze")], check=True,
                           stdout=subprocess.DEVNULL)
        finally:
            for p in locked:
                p.chmod(0o644)
        out = list(csv.DictReader(open(repo / "metrics/train_input_vs_gt.csv")))
        n_hazy = sum(r["split"] == "train" and r["role"] == "hazy" for r in rows)
        assert len(out) == n_hazy, (len(out), n_hazy)
        assert [r["image_id"] for r in out] == sorted(r["image_id"] for r in out)
        assert set(out[0]) >= {"image_id", "gt_path", "scene_id", "psnr", "ssim", "ciede", "brightness_I",
                                "contrast_I", "saturation_I", "brightness_G", "contrast_G", "saturation_G"}
        for f in FIGS:
            assert (repo / f"analysis/eda/{f}.png").exists(), f
        print((repo / "analysis/eda/summary.md").read_text())
        if len(sys.argv) > 1:  # keep figures for a look
            shutil.copytree(repo / "analysis/eda", sys.argv[1], dirs_exist_ok=True)
    print("ok test_eda")


if __name__ == "__main__":
    main()
