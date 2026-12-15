"""Steps B-D (G0): scene grouping, contact sheets, T/runtime50/unused/E splits, leakage check.

python -I src/splits.py --data /kaggle/input/<stage1-output>/lmhaze
Writes data/scenes.csv, data/splits/*.txt, data/leakage_report.md, data/leakage_closest20.png,
data/scene_sheets/*.png (TRAIN only). Test GTs are hashed automatically; only the 20 closest T-E pairs are drawn.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv
from collections import Counter, defaultdict

import numpy as np
import yaml

from src.leakage import compare
from src.phash_groups import contact_sheet, phash_bits, union_find_groups
from src.runlog import ROOT, RunLog

P = yaml.safe_load(open(ROOT / "configs/protocol.yaml"))
THR = P["phash"]["flag_if_hamming_le"]


def gt_of(hazy_path, gt_by_name):
    """Pairing rule (data/README.md): hazy/<name> <-> GT/<name>, same file name. Confirm after notebook 01."""
    return gt_by_name[Path(hazy_path).name]


def load_pairs(manifest):
    rows = list(csv.DictReader(open(manifest)))
    pairs = {}  # image_id (hazy relative path) -> (split, gt relative path, gt sha)
    for split in ("train", "test"):
        gts = {Path(r["path"]).name: r for r in rows if r["split"] == split and r["role"] == "gt"}
        for r in rows:
            if r["split"] == split and r["role"] == "hazy":
                g = gt_of(r["path"], gts)
                pairs[r["path"]] = (split, g["path"], g["sha256"])
    return pairs


def group_split(pairs, split, data):
    """-> {image_id: scene_id}, {(split, sha): bool(64)}, {(split, sha): gt path}."""
    # GT key = (split, sha256): an identical GT file in train and test is exactly the leak we look for
    sha_path = {}
    for _, (s, gp, sha) in sorted(pairs.items()):
        if s == split:
            sha_path.setdefault((s, sha), gp)
    shas = sorted(sha_path, key=sha_path.get)
    H = np.stack([phash_bits(Path(data) / sha_path[s]) for s in shas])
    comp = union_find_groups(H, THR)
    # deterministic scene ids: components ordered by their first GT path
    first = {}
    for s, c in zip(shas, comp):
        first.setdefault(c, sha_path[s])
    cid = {c: f"{split}_s{k:04d}" for k, c in enumerate(sorted(first, key=first.get))}
    sha_scene = {s: cid[c] for s, c in zip(shas, comp)}
    img_scene = {i: sha_scene[(s, sha)] for i, (s, _, sha) in pairs.items() if s == split}
    return img_scene, dict(zip(shas, H)), sha_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root containing train/ and test/ from notebook 01")
    a = ap.parse_args()
    D = ROOT / "data"
    (D / "splits").mkdir(parents=True, exist_ok=True)
    (D / "scene_sheets").mkdir(exist_ok=True)
    pairs = load_pairs(D / "manifest.csv")
    with RunLog("stage2_splits", seed=[P["seed_T_draw"], P["seed_runtime_draw"]], inputs=pairs) as log:
        scene, hashes, sha_path, sha_scene = {}, {}, {}, {}
        for split in ("train", "test"):
            s, h, sp = group_split(pairs, split, a.data)
            scene.update(s); hashes[split] = h; sha_path.update(sp)
        for i, (s, _, sha) in pairs.items():
            sha_scene[(s, sha)] = scene[i]
        members = defaultdict(list)
        for i in sorted(scene):
            members[scene[i]].append(i)

        # B.3: size distribution (both splits, numbers only); sheets for train only
        rep = []
        for split in ("train", "test"):
            sz = Counter(len(v) for k, v in members.items() if k.startswith(split))
            rep.append(f"{split}: {sum(sz.values())} scenes; size distribution {dict(sorted(sz.items()))}")
        print("\n".join(rep))
        train_scenes = sorted(k for k in members if k.startswith("train"))
        odd = [k for k in train_scenes if len(members[k]) != 8]
        rnd = [train_scenes[j] for j in np.random.default_rng(P["seed_T_draw"]).choice(len(train_scenes), 20, replace=False)]

        def sheet_row(k):  # distinct GTs of the scene, then up to 8 of its hazy images
            gts = sorted({sha_path[("train", pairs[i][2])] for i in members[k]})
            return (f"{k} n={len(members[k])} gts={len(gts)}", [Path(a.data) / p for p in gts + members[k][:8]][:12])
        for name, ks in [("size_not_8", odd), ("random20", rnd)]:
            for c in range(0, len(ks), 25):
                if ks:
                    contact_sheet([sheet_row(k) for k in ks[c:c + 25]], D / f"scene_sheets/{name}_{c // 25:02d}.png")

        # C + D: draw T over a permutation; flagged (leaky) scenes skipped and replaced by the next one
        E_hash = hashes["test"]
        all_flag, _, _ = compare(hashes["train"], E_hash, THR, k=0)
        leaky = {sha_scene[t] for _, t, _ in all_flag}
        order = [train_scenes[j] for j in np.random.default_rng(P["seed_T_draw"]).permutation(len(train_scenes))]
        T, removed, pos = [], [], 0
        while len(T) < P["n_T_scenes"]:
            k = order[pos]; pos += 1
            (removed if k in leaky else T).append(k)
        replacements = order[P["n_T_scenes"]:pos]

        rest = sorted(set(train_scenes) - set(T) - leaky)
        R, n = [], 0
        for j in np.random.default_rng(P["seed_runtime_draw"]).permutation(len(rest)):
            if n >= P["n_runtime_images"]:
                break
            R.append(rest[j]); n += len(members[rest[j]])
        U = sorted(set(train_scenes) - set(T) - set(R))
        E = sorted(k for k in members if k.startswith("test"))

        ids = {nm: sorted(i for k in ks for i in members[k]) for nm, ks in
               [("T", T), ("runtime50", R), ("unused", U), ("E", E)]}
        names = list(ids)
        for x in range(4):
            for y in range(x + 1, 4):
                assert not set(ids[names[x]]) & set(ids[names[y]]), (names[x], names[y])
        # D.2: every image of a scene in one split (scene -> exactly one split)
        where = defaultdict(set)
        for nm, ks in [("T", T), ("runtime50", R), ("unused", U), ("E", E)]:
            for k in ks:
                where[k].add(nm)
        assert all(len(v) == 1 for v in where.values()) and len(where) == len(members)
        assert sum(map(len, ids.values())) == len(pairs)
        for nm, v in ids.items():
            (D / f"splits/{nm}.txt").write_text("\n".join(v) + "\n")
        with open(D / "scenes.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split", "scene_id", "indoor_outdoor"])
            for i in sorted(scene):
                w.writerow([i, pairs[i][0], scene[i], "unlabelled"])  # DEVIATIONS.md #5

        # D.3-D.6 on final T
        T_hash = {s: h for s, h in hashes["train"].items() if sha_scene[s] in set(T)}
        flagged, close, dist = compare(T_hash, E_hash, THR)
        contact_sheet([(f"d={d}  T {sha_scene[t]} | E {sha_scene[e]}", [Path(a.data) / sha_path[t], Path(a.data) / sha_path[e]])
                       for d, t, e in close], D / "leakage_closest20.png", thumb=(480, 320))
        rem_flags = [(d, sha_scene[t], sha_scene[e]) for d, t, e in all_flag if sha_scene[t] in set(removed)]
        md = [
            "# Leakage report (step D)", "",
            f"- pHash: {P['phash']['function']} after {P['phash']['preprocess']}; flag if Hamming <= {THR}",
            f"- T GTs (distinct sha256): {len(T_hash)}; E GTs (distinct sha256): {len(E_hash)}; pairs compared: {len(dist)}",
            f"- T: {len(T)} scenes / {len(ids['T'])} images; runtime50: {len(R)} scenes / {len(ids['runtime50'])} images; "
            f"unused: {len(U)} scenes / {len(ids['unused'])} images; E: {len(E)} scenes / {len(ids['E'])} images",
            f"- Train scenes with any GT within {THR} of an E GT: {len(leaky)} (all excluded from T and runtime50)",
            f"- Flagged pairs in final T: {len(flagged)} " + (str([(d, sha_scene[t], sha_scene[e]) for d, t, e in flagged]) if flagged else ""),
            f"- Scenes removed from T (in draw order): {removed or 'none'}; flagged pairs: {rem_flags or 'none'}",
            f"- Replacements (next in rng order): {replacements or 'none'}",
            f"- Hamming distance over final T x E: min {dist.min()}, 1st percentile {np.percentile(dist, 1):.1f}, median {np.median(dist):.1f}",
            "- 20 closest pairs: data/leakage_closest20.png", "",
            "| rank | d | T scene | E scene |", "|---|---|---|---|",
            *[f"| {r + 1} | {d} | {sha_scene[t]} | {sha_scene[e]} |" for r, (d, t, e) in enumerate(close)], "",
            "## Farhan's visual verdict on the 20 closest pairs", "", "_(to be filled by Farhan)_", "",
            "## Scene grouping", "", *[f"- {x}" for x in rep],
        ]
        (D / "leakage_report.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))
        log["removed_from_T"] = removed
        log["n_flagged_final_T"] = len(flagged)


if __name__ == "__main__":
    main()
