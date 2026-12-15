"""End-to-end check of src/splits.py on a synthetic LMHaze-like tree (no real data).
python -I tests/test_splits.py   (~1-2 min; runs in a temp copy of the repo)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

from src.runlog import ROOT, sha256_file

N_TRAIN, N_TEST = 200, 12


def scene_img(rng):
    return np.asarray(Image.fromarray(rng.integers(0, 256, (6, 9, 3), dtype=np.uint8)).resize((1200, 800), Image.BICUBIC))


def build(root, rng):
    rows, scenes = [], {}
    gts = {}
    for split, n in [("train", N_TRAIN), ("test", N_TEST)]:
        for s in range(n):
            g = scene_img(rng)
            if split == "test" and s == 0:
                g = gts[("train", 3)]  # exact duplicate of a train scene -> must be flagged
            gts[(split, s)] = g
            for lvl in range(1 + s % 3):  # scene sizes 1..3
                name = f"{s:04d}_{lvl}.png"
                for role, arr in [("GT", g), ("hazy", np.clip(g * 0.6 + 90, 0, 255).astype(np.uint8))]:
                    p = root / split / role / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(arr).save(p)
                    rows.append({"split": split, "path": str(p.relative_to(root)), "role": role.lower(),
                                 "sha256": sha256_file(p), "width": 1200, "height": 800})
                scenes[f"{split}/hazy/{name}"] = (split, s)
    return rows, scenes


def main():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        repo = t / "repo"
        shutil.copytree(ROOT, repo, ignore=shutil.ignore_patterns("data", "logs", ".git", "notebooks"))
        (repo / "data").mkdir()
        rows, truth = build(t / "lmhaze", rng)
        with open(repo / "data/manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        subprocess.run([sys.executable, "-I", str(repo / "src/splits.py"), "--data", str(t / "lmhaze")], check=True,
                       stdout=subprocess.DEVNULL)
        sc = {r["image_id"]: r["scene_id"] for r in csv.DictReader(open(repo / "data/scenes.csv"))}
        # scene grouping recovers the truth (as a partition)
        assert len(set(sc.values())) == N_TRAIN + N_TEST
        by_true = {}
        for i, s in sc.items():
            assert by_true.setdefault(truth[i], s) == s
        sp = {n: set((repo / f"data/splits/{n}.txt").read_text().split()) for n in ["T", "runtime50", "unused", "E"]}
        T_scenes = {sc[i] for i in sp["T"]}
        assert len(T_scenes) == 150
        assert sc["train/hazy/0003_0.png"] not in T_scenes | {sc[i] for i in sp["runtime50"]}  # leaky scene excluded
        assert 50 <= len(sp["runtime50"]) < 53
        assert len(sp["E"]) == sum(1 + s % 3 for s in range(N_TEST))
        rep = (repo / "data/leakage_report.md").read_text()
        assert "min 0" not in rep  # leaky scene not in final T
        assert (repo / "data/leakage_closest20.png").exists()
        print(rep)
        # determinism: second run gives identical splits
        subprocess.run([sys.executable, "-I", str(repo / "src/splits.py"), "--data", str(t / "lmhaze")], check=True,
                       stdout=subprocess.DEVNULL)
        assert sp["T"] == set((repo / "data/splits/T.txt").read_text().split())
    print("ok test_splits")


if __name__ == "__main__":
    main()
