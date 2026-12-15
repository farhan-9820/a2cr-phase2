"""Step I.2-I.6: policies, rates, paired scene-level bootstrap, success criteria. Pure numpy/pandas.

Input table (one row per image, one method): image_id, scene_id, level, delta_full, delta_weaker,
optional flag_{lpips,ciede,ssim}_{weaker,full}, score columns. delta_none == 0 and flags for none are False.
"""
import numpy as np
import pandas as pd

from src.rules import HARM_DB, apply_rule, deltas

IMPROVE_DB = 0.5
POLICIES = ["always_full", "always_weaker", "always_none", "rule", "oracle"]
FLAGS = ["lpips", "ciede", "ssim"]


def policy_actions(df, rule):
    n, D = len(df), deltas(df)
    return {"always_full": np.full(n, 2), "always_weaker": np.full(n, 1), "always_none": np.zeros(n, int),
            "rule": apply_rule(df[rule["score"]].to_numpy(float), rule["d"], rule["tau0"], rule["tau1"]),
            # oracle: best delta per image (GT-based upper bound); ties -> lighter touch (none < weaker < full)
            "oracle": D.argmax(1)}


def chosen(df, act):
    D = deltas(df)
    out = pd.DataFrame({"delta": D[np.arange(len(df)), act], "action": act})
    for f in FLAGS:
        cols = [f"flag_{f}_{a}" for a in ("weaker", "full")]
        if all(c in df for c in cols):
            F = np.stack([np.zeros(len(df), bool), df[cols[0]].to_numpy(bool), df[cols[1]].to_numpy(bool)], 1)
            out[f"flag_{f}"] = F[np.arange(len(df)), act]
    return out


def summary(df, acts):
    mean_full = deltas(df)[:, 2].mean()
    rows = []
    for p, a in acts.items():
        c = chosen(df, a)
        r = {"policy": p, "harm": (c.delta < HARM_DB).mean(), "improve": (c.delta > IMPROVE_DB).mean(),
             "mean_delta": c.delta.mean(), "median_delta": c.delta.median(),
             "R": c.delta.mean() / mean_full if mean_full != 0 else np.nan,
             **{f"share_{nm}": (a == k).mean() for k, nm in enumerate(["none", "weaker", "full"])},
             **{c_: c[c_].mean() for c_ in c if c_.startswith("flag_")}}
        r["neutral"] = 1 - r["harm"] - r["improve"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("policy")


def breakdown(df, acts, by="level"):
    """Harm / mean delta per policy within each value of `by` (e.g. within-scene haze rank)."""
    rows = []
    for p, a in acts.items():
        c = chosen(df, a).assign(g=df[by].to_numpy())
        for g, x in c.groupby("g"):
            rows.append({"policy": p, by: g, "n": len(x), "harm": (x.delta < HARM_DB).mean(), "mean_delta": x.delta.mean()})
    return pd.DataFrame(rows)


def bootstrap(df, acts, B=10_000, seed=20261205):
    """Paired, scene-level: resample scenes with replacement; all policies share the same resamples.
    -> DataFrame of B rows with harm_<p>, mean_<p>, R_<p>, contrast (= harm(always_full) - harm(rule))."""
    sc = pd.factorize(df["scene_id"])[0]
    nS = sc.max() + 1
    rng = np.random.default_rng(seed)
    W = np.zeros((B, nS))
    np.add.at(W, (np.repeat(np.arange(B), nS), rng.integers(0, nS, B * nS)), 1)
    n = W @ np.bincount(sc, minlength=nS)
    D = deltas(df)
    full_sum = W @ np.bincount(sc, D[:, 2], nS)
    out = {}
    for p, a in acts.items():
        dl = D[np.arange(len(df)), a]
        out[f"harm_{p}"] = W @ np.bincount(sc, (dl < HARM_DB).astype(float), nS) / n
        s = W @ np.bincount(sc, dl, nS)
        out[f"mean_{p}"] = s / n
        out[f"R_{p}"] = s / full_sum
    out["contrast"] = out["harm_always_full"] - out["harm_rule"]
    return pd.DataFrame(out)


def ci(x):
    return tuple(np.percentile(x, [2.5, 97.5]))


def success(summ, boot):
    """Brief I.5 + I.6 edge cases. 'CI excludes 0' is implemented as lower bound > 0 (harm reduced)."""
    hf, hr = summ.loc["always_full", "harm"], summ.loc["rule", "harm"]
    mf, mr = summ.loc["always_full", "mean_delta"], summ.loc["rule", "mean_delta"]
    lo, hi = ci(boot["contrast"])
    no_harm, nonpos = hf == 0, mf <= 0
    c1 = (hr == 0) if no_harm else (hf - hr) / hf >= 0.5
    c2 = (mr >= mf) if nonpos else summ.loc["rule", "R"] >= 0.85
    c3 = lo > 0
    if no_harm and nonpos:
        verdict = "descriptive only (zero harm and non-positive mean delta for always-full)"
    elif no_harm:
        verdict = "no harm to reduce" + (" (rule also harm-free)" if c1 else " (rule introduces harm)")
    else:
        verdict = "SUCCESS" if (c1 and c2 and c3) else "not met"
    return {"harm_full": hf, "harm_rule": hr, "rel_harm_drop": (hf - hr) / hf if hf else np.nan,
            "c1_harm": bool(c1), "c2_retention": bool(c2), "c3_ci_excludes_0": bool(c3),
            "contrast": hf - hr, "contrast_ci": (lo, hi), "edge_zero_harm": bool(no_harm),
            "edge_nonpos_mean": bool(nonpos), "verdict": verdict}
