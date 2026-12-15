"""Steps H.4-H.6 (freeze) and I (report) on per-image tables metrics/<method>_<split>.csv.

python -I src/results.py freeze --gate G1          # T: rule search -> rules/rule_<method>.json + sha256
python -I src/results.py report --split E --gate G2 # E: policies, bootstrap, success, charts
python -I src/results.py report --synthetic         # fake data, every chart watermarked SYNTHETIC
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np
import pandas as pd
import yaml

from src import evaluate as ev, plots, rules
from src.runlog import ROOT, RunLog, sha256_file

P = yaml.safe_load(open(ROOT / "configs/protocol.yaml"))
ELIGIBLE = {"a2cr": ["s1", "s2"], "corun": ["s2", "s3"]}
GATE_FOR = {"T": "G1", "E": "G2"}


def synthetic(method, n_scenes=140, seed=0):
    """Fake per-image table with the real columns. For testing charts and logic only."""
    rng = np.random.default_rng(seed + (method == "corun"))
    rows = []
    for k in range(n_scenes):
        for lvl in np.repeat(np.arange(1, 6), rng.integers(1, 4)):
            haze = lvl / 8 + rng.normal(0, .05)
            full = rng.normal(4 * haze - 0.8, 1.2)
            rows.append({"image_id": f"syn/{k}_{lvl}_{len(rows)}", "scene_id": f"syn_s{k:04d}", "level": lvl,
                         "delta_full": full, "delta_weaker": 0.6 * full + rng.normal(0, .3),
                         "s1": 1 - haze + rng.normal(0, .15), "s2": haze + rng.normal(0, .15),
                         "s3": rng.gamma(2, .02) + 0.05 * (full < -0.5),
                         **{f"flag_{f}_{a}": rng.random() < .1 for f in ev.FLAGS for a in ("weaker", "full")}})
    return pd.DataFrame(rows)


def load(method, split):
    return pd.read_csv(ROOT / f"metrics/{method}_{split}.csv")


def freeze(methods):
    out = {}
    for m in methods:
        rule = rules.search(load(m, "T"), ELIGIBLE[m])
        path = ROOT / f"rules/rule_{m}.json"
        path.parent.mkdir(exist_ok=True)
        rules.to_json(rule, path)
        out[m] = sha256_file(path)
        print(path.read_text(), "\nSHA-256", out[m])
    return out


def report(methods, split, synthetic_mode):
    tag = "synthetic" if synthetic_mode else split
    od = ROOT / f"analysis/results_{tag}"
    od.mkdir(parents=True, exist_ok=True)
    res, bd = {}, {}
    for m in methods:
        if synthetic_mode:
            rule = rules.search(synthetic(m, seed=10), ELIGIBLE[m])  # "T"
            df = synthetic(m, seed=20)                               # "E"
        else:
            rule, df = rules.from_json(ROOT / f"rules/rule_{m}.json"), load(m, split)
        acts = ev.policy_actions(df, rule)
        summ = ev.summary(df, acts)
        boot = ev.bootstrap(df, acts, B=10_000, seed=P["seed_bootstrap"])
        succ = ev.success(summ, boot)
        res[m] = dict(df=df, acts=acts, summ=summ, boot=boot, succ=succ, rule=rule)
        bd[m] = ev.breakdown(df, acts, "level")
        summ.to_csv(od / f"summary_{m}.csv")
        bd[m].to_csv(od / f"breakdown_level_{m}.csv", index=False)
        with open(od / f"success_{m}.json", "w") as f:
            json.dump(succ, f, indent=1, default=float)
        print(f"\n== {m} ({tag}) rule: {rule['score']} d={rule['d']} tau0={rule['tau0']:.4g} tau1={rule['tau1']:.4g}")
        print(summ.round(3).to_string())
        print({k: v for k, v in succ.items()})
    banner = "SYNTHETIC - NOT REAL RESULTS" if synthetic_mode else None
    plots.policy_bars(res, od / "policy_rates.png", banner)
    plots.delta_violin(res, od / "delta_psnr.png", banner)
    plots.score_scatter(res, od / "score_vs_delta.png", banner)
    plots.bootstrap_and_breakdowns(res, bd, od / "bootstrap_breakdowns.png", banner)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "report"])
    ap.add_argument("--split", default="E")
    ap.add_argument("--gate", default="", help="G1 for freeze (T), G2 for report on E: Farhan must have opened it")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--methods", nargs="+", default=["a2cr", "corun"])
    a = ap.parse_args()
    if not a.synthetic:
        need = "G1" if a.cmd == "freeze" else GATE_FOR.get(a.split, "G2")
        if a.gate != need:
            sys.exit(f"refused: {a.cmd} on {'T' if a.cmd == 'freeze' else a.split} needs --gate {need} (Farhan opens gates)")
        if a.cmd == "report" and a.split == "E" and not all((ROOT / f"rules/rule_{m}.json").exists() for m in a.methods):
            sys.exit("refused: rules must be frozen before E is evaluated")
    with RunLog(f"results_{a.cmd}_{'synthetic' if a.synthetic else a.split}", seed=P["seed_bootstrap"]):
        freeze(a.methods) if a.cmd == "freeze" else report(a.methods, a.split, a.synthetic)


if __name__ == "__main__":
    main()
