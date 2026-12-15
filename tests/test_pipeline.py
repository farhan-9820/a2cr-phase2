"""End-to-end on a synthetic tree (no real data): splits -> fake method outputs -> build_table (T) -> freeze.
Also checks the gate guards refuse without the gate flag. python -I tests/test_pipeline.py  (~3 min, needs torch+lpips)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import json
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

from src.runlog import ROOT
from tests.test_splits import build


def sh(*args, ok=True):
    p = subprocess.run([sys.executable, "-I", *map(str, args)], capture_output=True, text=True)
    assert (p.returncode == 0) == ok, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout + p.stderr


def main():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        repo = t / "repo"
        shutil.copytree(ROOT, repo, ignore=shutil.ignore_patterns("data", "logs", ".git", "notebooks", "metrics", "rules", "analysis"))
        (repo / "data").mkdir()
        rows, _ = build(t / "lmhaze", rng)
        with open(repo / "data/manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        sh(repo / "src/splits.py", "--data", t / "lmhaze")
        T = (repo / "data/splits/T.txt").read_text().split()
        # fake method outputs: J = hazy pushed toward GT by a random amount (some overshoot -> harm)
        for i in T:
            I = np.asarray(Image.open(t / "lmhaze" / i), dtype=np.float32)
            G = np.asarray(Image.open(t / "lmhaze" / i.replace("/hazy/", "/GT/")), dtype=np.float32)
            for m in ("a2cr", "ridcp"):
                od = t / "out" / m / "T"
                k = rng.uniform(0.2, 1.8)
                J = np.clip(I + k * (G - I), 0, 255).astype(np.uint8)
                for sub, arr in [("full", J), ("full_flip", J[:, ::-1])]:
                    (od / sub).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(arr).save(od / sub / (Path(i).stem + ".png"))
                (od / "sigmaD").mkdir(exist_ok=True)
                np.save(od / "sigmaD" / (Path(i).stem + "_sigmaD.npy"), rng.random((800, 1200), dtype=np.float32) * k)
        args = ["--split", "T", "--data", t / "lmhaze", "--outputs", t / "out"]
        assert "refused" in sh(repo / "src/build_table.py", "--method", "ridcp", *args, ok=False)
        assert "refused" in sh(repo / "src/build_table.py", "--method", "ridcp", "--split", "E", "--gate", "G1",
                               "--data", t / "lmhaze", "--outputs", t / "out", ok=False)
        for m in ("a2cr", "ridcp"):
            sh(repo / "src/build_table.py", "--method", m, "--gate", "G1", *args)
        import pandas as pd
        df = pd.read_csv(repo / "metrics/ridcp_T.csv")
        assert len(df) == len(T) and df.delta_full.notna().all() and (df.s3 == 0).all()  # fake f(flip(I)) = flip(J) exactly
        assert (df.level >= 1).all() and df.groupby("scene_id").level.max().equals(df.groupby("scene_id").size())
        assert "refused" in sh(repo / "src/results.py", "freeze", ok=False)
        assert "refused" in sh(repo / "src/results.py", "report", "--split", "E", "--gate", "G2", ok=False)  # no rules yet
        out = sh(repo / "src/results.py", "freeze", "--gate", "G1")
        r = json.load(open(repo / "rules/rule_a2cr.json"))
        assert r["score"] in ("s1", "s2") and "SHA-256" in out
        print(out[-1500:])
    print("ok test_pipeline")


if __name__ == "__main__":
    main()
