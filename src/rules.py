"""Step H.4: per-method rule search on T (brief 6.H). Pure numpy; no data access.

Table columns used: delta_full, delta_weaker (delta_none == 0 by construction) and the score columns.
Action for s' = d*s:  none if s' < tau0,  weaker if tau0 <= s' < tau1,  full if s' >= tau1.
"""
import json

import numpy as np

HARM_DB = -0.5
ACTIONS = np.array(["none", "weaker", "full"])


def apply_rule(s, d, tau0, tau1):
    """-> action index per image: 0 none, 1 weaker, 2 full."""
    sp = d * np.asarray(s, dtype=np.float64)
    return np.where(sp < tau0, 0, np.where(sp < tau1, 1, 2))


def deltas(df):
    """(n,3) matrix of delta PSNR for [none, weaker, full]."""
    return np.stack([np.zeros(len(df)), df["delta_weaker"].to_numpy(float), df["delta_full"].to_numpy(float)], 1)


def evaluate_actions(D, act):
    """D: (n,3) deltas; act: (n,) action idx -> harm rate, mean delta, share full."""
    dl = D[np.arange(len(D)), act]
    return float((dl < HARM_DB).mean()), float(dl.mean()), float((act == 2).mean())


def search(df, scores):
    """Brief H.4. Minimise harm s.t. retention >= 0.90 (or mean >= mean_full if mean_full <= 0);
    tie-breaks: higher mean delta, then larger share of full; remaining exact ties: first in
    iteration order (scores as given, d=+1 before -1, tau0 then tau1 ascending)."""
    D = deltas(df)
    mean_full = D[:, 2].mean()
    ok = (lambda m: m / mean_full >= 0.90) if mean_full > 0 else (lambda m: m >= mean_full)
    best = None
    for score in scores:
        s = df[score].to_numpy(float)
        for d in (1, -1):
            taus = np.concatenate([[-np.inf], np.percentile(d * s, np.arange(0, 101, 2)), [np.inf]])
            for i, t0 in enumerate(taus):
                for t1 in taus[i:]:
                    h, m, f = evaluate_actions(D, apply_rule(s, d, t0, t1))
                    if not ok(m):
                        continue
                    key = (h, -m, -f)
                    if best is None or key < best[0]:
                        best = (key, dict(score=score, d=d, tau0=float(t0), tau1=float(t1),
                                          harm=h, mean_delta=m, share_full=f))
    rule = best[1] if best else dict(score=scores[0], d=1, tau0=-np.inf, tau1=-np.inf)  # always-full fallback
    rule["mean_delta_always_full"] = float(mean_full)
    rule["retention"] = float(rule.get("mean_delta", mean_full) / mean_full) if mean_full != 0 else None
    rule["constraint"] = "R>=0.90" if mean_full > 0 else "mean(rule)>=mean(always-full)"
    rule["n_images"] = len(df)
    return rule


def to_json(rule, path):
    """tau0/tau1 are thresholds on s' = d * s in raw score units; +-inf stored as strings."""
    enc = {k: (("inf" if v > 0 else "-inf") if isinstance(v, float) and np.isinf(v) else v) for k, v in rule.items()}
    with open(path, "w") as f:
        json.dump(enc, f, indent=1, sort_keys=True)


def from_json(path):
    r = json.load(open(path))
    for k in ("tau0", "tau1"):
        r[k] = float(r[k])
    return r
