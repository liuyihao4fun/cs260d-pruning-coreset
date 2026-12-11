"""Tables and figure for the weight ablation (do the coreset weights cause the collapses?).

    python scripts/ablation_analysis.py results/raw/results_audit_ablation_xinran.jsonl \
        --baseline results/raw/results_audit_moderate.jsonl \
                   results/raw/results_audit_t4_cost95_20.jsonl results/raw/results_me.jsonl

Reads completed 30-epoch runs. The ablation journal holds three experiments:
  A. uniform weights (--no_weights) for craig / damage_fl (30 / 50 / 70 / 95% one-shot,
     95% with re-selection)
  B. random_cw: the Random subset with CRAIG cluster-size weights
  C. weight caps (--weight_cap) at 30% sparsity, 10% data (cap 0 = uncapped)
Baseline journals supply the weighted craig / damage_fl runs and plain random for
the same settings: the moderate grid (30-70%, L4), the T4 cost runs (95% / 20%) and
the original grid (results_me.jsonl, legacy records without GPU metadata). Where
several journals cover a setting, figures use the first one in BASELINE_PRIORITY.
The uncapped arm of C repeats the weighted runs in the ablation session itself.

Writes to results/:
  ablation_runs.csv     one row per run: final and lowest test accuracy, weight skew
  ablation_summary.csv  per setting and weighting: mean / std / min / max of final accuracy,
                        runs that finished below 85%, and mean weight skew
  ablation_weights.png  (a) dose-response of the weight cap; (b) final accuracy vs
                        largest weight for every run
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.audit import load_jsonl  # noqa: E402

COLORS = {"random": "#777777", "random_cw": "#2a9d55", "craig": "#d08a1c", "damage_fl": "#1f5fa8"}
FAILED_BELOW = 85.0   # final test accuracy (%) counted as a failed run
# same GPU as the ablation first, then the newest grid, then the legacy grid
BASELINE_PRIORITY = ["results_audit_t4_cost95_20", "results_audit_moderate", "results_me"]


def weighting(r):
    if r.get("no_weights"):
        return "uniform"
    if r["method"] == "random":
        return "none"
    cap = r.get("weight_cap") or 0.0
    return f"cap {cap:g}" if cap else "cluster-size"


def load(path, source):
    rows = []
    for r in load_jsonl(path):
        legacy = r.get("schema_version") is None and "status" not in r
        if not legacy and (r.get("status") != "completed" or r.get("schema_version") != 2):
            continue
        if r.get("epochs") != 30 or r.get("limit_train"):
            continue
        st = r.get("sel_stats") or [{}]
        rows.append({
            "source": source, "method": r["method"], "sparsity": r["sparsity"], "frac": r["frac"],
            "reselect_every": r["reselect_every"], "weighting": weighting(r),
            "weight_cap": r.get("weight_cap") or 0.0, "seed": r["seed"],
            "final_acc": r["final_acc"], "min_acc": min(r["curve"]),
            # over all selections (re-selection runs select several times)
            "w_max_over_mean": max(s.get("w_max_over_mean", float("nan")) for s in st),
            "w_top1pct_share": max(s.get("w_top1pct_share", float("nan")) for s in st),
            "w_ess_frac": min(s.get("w_ess_frac", float("nan")) for s in st),
            "skipped_steps": r.get("skipped_optimizer_steps"), "gpu": (r.get("metadata") or {}).get("gpu_model", "unknown (legacy)")})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("journal")
    p.add_argument("--baseline", nargs="*", default=[],
                   help="journals with the weighted / random runs for the same settings")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    rows = load(a.journal, "ablation")
    if not rows:
        raise SystemExit("no completed v2 records")
    abl = pd.DataFrame(rows)
    df = abl
    if a.baseline:
        base = pd.DataFrame([row for path in a.baseline
                             for row in load(path, os.path.splitext(os.path.basename(path))[0])])
        settings = abl[["sparsity", "frac", "reselect_every"]].drop_duplicates()
        base = base.merge(settings, on=["sparsity", "frac", "reselect_every"])
        df = pd.concat([abl, base], ignore_index=True)
    df = df.sort_values(["reselect_every", "sparsity", "frac", "method", "weighting", "seed"])
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "ablation_runs.csv"), index=False)

    keys = ["reselect_every", "sparsity", "frac", "method", "weighting", "source", "gpu"]
    g = df.groupby(keys)
    summ = g.final_acc.agg(["count", "mean", "std", "min", "max"]).round(2)
    summ.columns = ["seeds", "final_acc", "final_acc_std", "final_acc_min", "final_acc_max"]
    summ[f"failed_below_{FAILED_BELOW:g}"] = g.final_acc.apply(lambda s: int((s < FAILED_BELOW).sum()))
    summ["w_max_over_mean"] = g.w_max_over_mean.mean().round(1)
    summ["w_top1pct_share"] = g.w_top1pct_share.mean().round(3)
    summ["w_ess_frac"] = g.w_ess_frac.mean().round(3)
    summ.to_csv(os.path.join(a.out, "ablation_summary.csv"))
    with pd.option_context("display.width", 200):
        print(summ.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    # (a) dose-response at 30% sparsity, 10% data, one-shot; uniform plotted as cap 1
    d = abl[(abl.sparsity == 0.3) & (abl.frac == 0.1) & (abl.reselect_every == 0)
            & abl.method.isin(["craig", "damage_fl"])].copy()
    d = d[d.weighting.isin(["uniform", "cluster-size"]) | d.weighting.str.startswith("cap")]
    uncapped = 400.0   # x position of the uncapped arm
    d["x"] = [1.0 if w == "uniform" else (c if c else uncapped) for w, c in zip(d.weighting, d.weight_cap)]
    for i, m in enumerate(["craig", "damage_fl"]):
        dm = d[d.method == m]
        ax1.scatter(dm.x * (1 + 0.06 * (2 * i - 1)), dm.final_acc, s=16, color=COLORS[m], alpha=0.6)
        mean = dm.groupby("x").final_acc.mean()
        ax1.plot(mean.index, mean.values, "-o", color=COLORS[m], ms=4, label=m)
    ax1.set_xscale("log")
    ticks = sorted(d.x.unique())
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(["1\n(uniform)" if t == 1 else ("none" if t == uncapped else f"{t:g}") for t in ticks])
    ax1.minorticks_off()
    ax1.set_xlabel("weight cap (multiple of mean weight)")
    ax1.set_ylabel("final test accuracy (%)")
    ax1.set_title("(a) 30% sparsity, 10% data: capping the weights")
    ax1.set_ylim(0, 100)
    ax1.legend(loc="lower left", fontsize=8)

    # (b) every one-shot run at 30 / 50% sparsity: accuracy vs largest weight
    d = df[(df.reselect_every == 0) & df.sparsity.isin([0.3, 0.5])]
    for m, c in COLORS.items():
        dm = d[d.method == m]
        if dm.empty:
            continue
        label = {"random_cw": "random_cw (Random subset, cluster weights)"}.get(m, m)
        ax2.scatter(dm.w_max_over_mean, dm.final_acc, s=16, color=c, alpha=0.65, label=label)
    ax2.set_xscale("log")
    ax2.set_xlabel("largest weight / mean weight (log)")
    ax2.set_title("(b) 30 / 50% sparsity, all one-shot runs")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "ablation_weights.png"), dpi=160)
    print("wrote", os.path.join(a.out, "ablation_weights.png"))
    plot_accuracy(df, a.out)


ARMS = [  # (method, weighting, label, color, hatch)
    ("craig", "cluster-size", "CRAIG, cluster-size weights", COLORS["craig"], ""),
    ("craig", "uniform", "CRAIG, uniform weights", COLORS["craig"], "///"),
    ("damage_fl", "cluster-size", "Damage-FL, cluster-size weights", COLORS["damage_fl"], ""),
    ("damage_fl", "uniform", "Damage-FL, uniform weights", COLORS["damage_fl"], "///"),
    ("random", "none", "Random", COLORS["random"], ""),
    ("random_cw", "cluster-size", "Random subset, cluster-size weights", COLORS["random_cw"], ""),
]


def plot_accuracy(df, out):
    """Grouped bars (mean over seeds, each seed as a dot) for the one-shot runs."""
    d = df[df.reselect_every == 0]
    # the uncapped arm of experiment C repeats the weighted runs; use the baseline journals
    d = d[~((d.source == "ablation") & (d.weighting == "cluster-size") & d.method.isin(["craig", "damage_fl"]))]
    if not (d.source != "ablation").any():
        return
    # one source per bar: the ablation itself, else the first baseline in BASELINE_PRIORITY
    rank = {name: i for i, name in enumerate(["ablation"] + BASELINE_PRIORITY)}
    d = d.assign(rank=d.source.map(rank).fillna(len(rank)))
    best = d.groupby(["sparsity", "frac", "method", "weighting"])["rank"].transform("min")
    d = d[d["rank"] == best]
    sps = [sp for sp in sorted(d.sparsity.unique())
           if d[(d.sparsity == sp) & (d.weighting == "uniform")].size]
    fracs = sorted(d.frac.unique())
    ncol = 2
    nrow = (len(sps) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.9 * nrow + 0.7), sharey=True, squeeze=False)
    width = 0.8 / len(ARMS)
    for ax, sp in zip(axes.flat, sps):
        for j, (m, wt, label, color, hatch) in enumerate(ARMS):
            for i, fr in enumerate(fracs):
                v = d[(d.sparsity == sp) & (d.frac == fr) & (d.method == m) & (d.weighting == wt)].final_acc
                if v.empty:
                    continue
                x = i + (j - (len(ARMS) - 1) / 2) * width
                ax.bar(x, v.mean(), width * 0.92, color=color, alpha=0.85 if not hatch else 0.35,
                       hatch=hatch, edgecolor=color, label=label)
                ax.scatter([x] * len(v), v, s=7, color="black", zorder=3)
        ax.set_xticks(range(len(fracs)))
        ax.set_xticklabels([f"{f:.0%} data" for f in fracs])
        ax.set_title(f"{sp:.0%} sparsity, one-shot selection")
        ax.set_ylim(0, 100)
        ax.axhline(90, color="#bbbbbb", lw=0.6, zorder=0)
    for ax in axes.flat[len(sps):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("final test accuracy (%)")
    handles, labels = {}, []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [label for _, _, label, _, _ in ARMS if label in handles]
    fig.legend([handles[l] for l in order], order, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.7 / (3.9 * nrow + 0.7), 1, 1))
    fig.savefig(os.path.join(out, "ablation_acc.png"), dpi=160)
    print("wrote", os.path.join(out, "ablation_acc.png"))


if __name__ == "__main__":
    main()
