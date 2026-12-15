"""Results charts (step I). Each function takes per-method results and writes one PNG.
`res` = {method: {"df", "acts", "summ", "boot", "succ", "rule"}} as built in src/results.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluate import POLICIES, ci
from src.rules import HARM_DB

COL = {"always_full": "#c0392b", "always_weaker": "#e67e22", "always_none": "#7f8c8d", "rule": "#2471a3", "oracle": "#27ae60"}
ACT_COL = ["#7f8c8d", "#e67e22", "#c0392b"]


def _save(fig, path, banner):
    if banner:
        fig.text(0.5, 0.5, banner, ha="center", va="center", fontsize=40, color="red", alpha=0.18, rotation=25)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def policy_bars(res, path, banner=None):
    fig, axes = plt.subplots(len(res), 3, figsize=(15, 4 * len(res)), squeeze=False)
    for r, (m, R) in enumerate(res.items()):
        for c, rate in enumerate(["harm", "improve", "neutral"]):
            ax = axes[r, c]
            v = [R["summ"].loc[p, rate] for p in POLICIES]
            ax.bar(range(5), v, color=[COL[p] for p in POLICIES])
            if rate == "harm":  # bootstrap CI exists for harm
                lo_hi = np.array([ci(R["boot"][f"harm_{p}"]) for p in POLICIES]).T
                ax.errorbar(range(5), v, yerr=[np.array(v) - lo_hi[0], lo_hi[1] - np.array(v)], fmt="none", c="k", capsize=4)
            ax.set_xticks(range(5), [p.replace("always_", "") for p in POLICIES])
            ax.set_ylim(0, 1)
            ax.set_title(f"{m}: {rate} rate" + (" (95% scene-bootstrap CI)" if rate == "harm" else ""))
            for i, x in enumerate(v):
                ax.text(i, x + 0.02, f"{x:.1%}", ha="center", fontsize=9)
    _save(fig, path, banner)


def delta_violin(res, path, banner=None):
    from src.evaluate import chosen
    fig, axes = plt.subplots(1, len(res), figsize=(7 * len(res), 5), squeeze=False)
    for ax, (m, R) in zip(axes[0], res.items()):
        data = [chosen(R["df"], R["acts"][p]).delta.to_numpy() for p in POLICIES]
        parts = ax.violinplot(data, showmeans=True, showmedians=True)
        for b, p in zip(parts["bodies"], POLICIES):
            b.set_facecolor(COL[p])
        ax.axhline(0, c="k", lw=0.8)
        ax.axhline(HARM_DB, c="r", ls="--", lw=0.8, label="harm threshold -0.5 dB")
        ax.set_xticks(range(1, 6), [f"{p.replace('always_', '')}\nR={R['summ'].loc[p, 'R']:.2f}" for p in POLICIES])
        ax.set_ylabel("ΔPSNR (dB) vs hazy input")
        ax.set_title(f"{m}: ΔPSNR per policy (mean/median marked)")
        ax.legend(loc="lower right")
    _save(fig, path, banner)


def score_scatter(res, path, banner=None):
    fig, axes = plt.subplots(1, len(res), figsize=(7 * len(res), 5), squeeze=False)
    for ax, (m, R) in zip(axes[0], res.items()):
        rule, df = R["rule"], R["df"]
        s = df[rule["score"]].to_numpy(float)
        ax.scatter(s, df["delta_full"], s=8, alpha=0.5, c=[ACT_COL[a] for a in R["acts"]["rule"]])
        lines = [(rule["tau0"], "τ0=τ1")] if rule["tau0"] == rule["tau1"] else [(rule["tau0"], "τ0"), (rule["tau1"], "τ1")]
        for t, lab in lines:
            if np.isfinite(t):
                ax.axvline(rule["d"] * t, c="k", ls="--", lw=1)  # s' = d*s  ->  s = d*tau
                ax.text(rule["d"] * t, ax.get_ylim()[1], lab, ha="left", va="top")
        ax.axhline(HARM_DB, c="r", ls=":", lw=0.8)
        ax.set_xlabel(f"{rule['score']} (raw units, d={rule['d']:+d})")
        ax.set_ylabel("ΔPSNR of always-full (dB)")
        ax.set_title(f"{m}: score vs ΔPSNR\ncolour = rule action (grey none / orange weaker / red full)")
    _save(fig, path, banner)


def bootstrap_and_breakdowns(res, bd, path, banner=None):
    """bd = {method: breakdown DataFrame (policy, level, n, harm, mean_delta)}."""
    fig, axes = plt.subplots(len(res), 3, figsize=(17, 4.5 * len(res)), squeeze=False)
    for r, (m, R) in enumerate(res.items()):
        ax = axes[r, 0]
        x = R["boot"]["contrast"]
        lo, hi = ci(x)
        ax.hist(x, bins=60, color="#5d6d7e")
        for v in (lo, hi):
            ax.axvline(v, c="k", ls="--")
        ax.axvline(0, c="r")
        ax.set_title(f"{m}: harm(full) − harm(rule), 95% CI [{lo:.3f}, {hi:.3f}]\nverdict: {R['succ']['verdict']}")
        ax = axes[r, 1]
        sh = R["summ"][["share_none", "share_weaker", "share_full"]]
        bottom = np.zeros(len(sh))
        for k, col in enumerate(sh):
            ax.bar(range(len(sh)), sh[col], bottom=bottom, color=ACT_COL[k], label=col[6:])
            bottom += sh[col].to_numpy()
        ax.set_xticks(range(len(sh)), [p.replace("always_", "") for p in sh.index])
        ax.set_title(f"{m}: action shares")
        ax.legend()
        ax = axes[r, 2]
        b = bd[m]
        for p in POLICIES:
            x = b[b.policy == p]
            ax.plot(x["level"], x["harm"], "o-", c=COL[p], label=p.replace("always_", ""))
        ax.set_xlabel("within-scene haze quintile (1 = lightest 20%, by PSNR(I,G))")
        ax.set_ylabel("harm rate")
        ax.set_title(f"{m}: harm by haze level")
        ax.legend(fontsize=8)
    _save(fig, path, banner)
