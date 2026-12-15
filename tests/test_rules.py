"""Rule search (H.4) and evaluation (I) on hand-made tables. python -I tests/test_rules.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile

import numpy as np
import pandas as pd

from src import evaluate as ev, rules


def table(full, weaker, s, scenes=None):
    n = len(full)
    return pd.DataFrame({"image_id": range(n), "scene_id": scenes if scenes is not None else range(n), "level": 1,
                         "delta_full": full, "delta_weaker": weaker, "s": s})


def test_apply_rule_boundaries():
    s = np.array([0., 1., 2., 3.])
    assert list(rules.apply_rule(s, 1, 1., 2.)) == [0, 1, 2, 2]     # s'<t0 none; t0<=s'<t1 weaker; s'>=t1 full
    assert list(rules.apply_rule(s, -1, -2., -1.)) == [2, 2, 1, 0]   # s'=-s: -3 -> none ... 0 -> full
    assert list(rules.apply_rule(s, 1, -np.inf, -np.inf)) == [2] * 4  # always-full


def test_search_finds_separating_rule():
    # low score -> dehazing hurts; high score -> helps a lot. Best: none below, full above.
    s = np.arange(100.)
    full = np.where(s < 20, -2.0, 3.0)
    r = rules.search(table(full, full / 2, s), ["s"])
    assert r["harm"] == 0 and r["d"] == 1 and 19 < r["tau0"] <= 20 and r["tau0"] == r["tau1"]
    assert r["retention"] >= 0.90


def test_search_respects_retention():
    # every harmful image also carries most of the gain: removing harm would lose retention -> always-full
    s = np.arange(10.)
    full = np.array([-1.0] * 2 + [0.1] * 7 + [50.0])
    full[9], s[9] = 50.0, 0.0  # big gain sits at the lowest score, next to the harmful ones
    s[:2] = [0.5, 0.6]
    r = rules.search(table(full, full / 2, s), ["s"])
    D = rules.deltas(table(full, full / 2, s))
    act = rules.apply_rule(s, r["d"], r["tau0"], r["tau1"])
    assert D[np.arange(10), act].mean() / full.mean() >= 0.90


def test_search_nonpositive_mean_full():
    s = np.arange(10.)
    full = np.array([-3.0] * 8 + [1.0] * 2)  # mean < 0
    r = rules.search(table(full, full / 2, s), ["s"])
    assert r["constraint"].startswith("mean(rule)") and r["harm"] == 0


def test_json_roundtrip():
    r = {"score": "s", "d": -1, "tau0": -np.inf, "tau1": 0.25}
    with tempfile.TemporaryDirectory() as d:
        rules.to_json(r, f"{d}/r.json")
        assert rules.from_json(f"{d}/r.json") == r


def test_policies_and_bootstrap():
    rng = np.random.default_rng(0)
    n = 300
    s = rng.random(n)
    full = np.where(s < 0.3, -1.0, 2.0) + rng.normal(0, .1, n)
    df = table(full, full / 2, s, scenes=np.repeat(np.arange(60), 5))
    rule = {"score": "s", "d": 1, "tau0": 0.3, "tau1": 0.3}
    acts = ev.policy_actions(df, rule)
    summ = ev.summary(df, acts)
    assert summ.loc["always_none", "harm"] == 0 and summ.loc["always_none", "mean_delta"] == 0
    assert summ.loc["always_full", "R"] == 1 and summ.loc["rule", "harm"] == 0
    assert (summ.loc["oracle", "mean_delta"] >= summ["mean_delta"]).all()
    b = ev.bootstrap(df, acts, B=500, seed=1)
    assert np.allclose(b["contrast"], b["harm_always_full"] - b["harm_rule"])
    assert (b["harm_always_none"] == 0).all() and np.allclose(b["R_always_full"], 1)
    assert b.equals(ev.bootstrap(df, acts, B=500, seed=1))  # deterministic
    succ = ev.success(summ, b)
    assert succ["verdict"] == "SUCCESS" and succ["contrast_ci"][0] > 0


def test_success_edge_cases():
    def summ(hf, hr, mf, mr, R):
        return pd.DataFrame({"harm": [hf, hr], "mean_delta": [mf, mr], "R": [R, R]}, index=["always_full", "rule"])
    boot = pd.DataFrame({"contrast": np.zeros(100)})
    assert ev.success(summ(0, 0, 1, 1, 1), boot)["verdict"].startswith("no harm to reduce")
    assert ev.success(summ(0, 0, -1, -1, 1), boot)["verdict"].startswith("descriptive only")
    assert ev.success(summ(.2, .05, 1, .9, .9), boot)["verdict"] == "not met"  # CI includes 0
    boot = pd.DataFrame({"contrast": np.linspace(.1, .2, 100)})
    assert ev.success(summ(.2, .05, -1, -.5, .5), boot)["c2_retention"]  # nonpositive mean -> mean(rule) >= mean(full)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
