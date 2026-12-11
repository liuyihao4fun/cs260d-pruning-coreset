"""Tables and figure for the moderate-sparsity experiment (30 / 50 / 70 / 80%).

    python scripts/moderate_analysis.py results/raw/results_audit_moderate.jsonl \
        results/raw/results_audit_moderate80_t4.jsonl

Reads only completed v2 records and writes to results/:
  moderate_runs.csv     one row per run: accuracy before / after fine-tuning, lowest test accuracy
                        during fine-tuning, and the skew of the coreset weights at selection
  moderate_summary.csv  mean, std, min and max of final accuracy over seeds, plus mean weight skew
  moderate_acc.png      final accuracy vs data fraction, one panel per sparsity (each seed shown)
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

COLORS = {"random": "#777777", "craig": "#d08a1c", "damage_fl": "#1f5fa8"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("journals", nargs="+")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    recs = [r for j in a.journals for r in load_jsonl(j) if r.get("status") == "completed" and r.get("schema_version") == 2]
    if not recs:
        raise SystemExit("no completed v2 records")
    rows = []
    for r in recs:
        st = (r.get("sel_stats") or [{}])[0]
        rows.append({"sparsity": r["sparsity"], "method": r["method"], "frac": r["frac"], "seed": r["seed"],
                     "pruned_acc": r["pruned_acc"], "final_acc": r["final_acc"], "min_acc": min(r["curve"]),
                     "train_acc_before_select": st.get("train_acc_before_select"),
                     "w_max_over_mean": st.get("w_max_over_mean"), "w_top1pct_share": st.get("w_top1pct_share"),
                     "gpu": r["metadata"]["gpu_model"]})
    df = pd.DataFrame(rows).sort_values(["sparsity", "frac", "method", "seed"])
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "moderate_runs.csv"), index=False)

    g = df.groupby(["sparsity", "frac", "method"])
    summ = g.final_acc.agg(["count", "mean", "std", "min", "max"]).round(2)
    summ.columns = ["seeds", "final_acc", "final_acc_std", "final_acc_min", "final_acc_max"]
    summ["pruned_acc"] = g.pruned_acc.mean().round(2)
    summ["w_max_over_mean"] = g.w_max_over_mean.mean().round(1)
    summ["w_top1pct_share"] = g.w_top1pct_share.mean().round(3)
    summ.to_csv(os.path.join(a.out, "moderate_summary.csv"))
    print(summ.to_string())

    sps = sorted(df.sparsity.unique())
    fig, axes = plt.subplots(1, len(sps), figsize=(4.2 * len(sps), 3.8), sharey=True)
    for ax, sp in zip(axes, sps):
        d = df[df.sparsity == sp]
        for i, (m, c) in enumerate(COLORS.items()):
            dm = d[d.method == m]
            x = dm.frac * 100 + (i - 1) * 0.6
            ax.scatter(x, dm.final_acc, color=c, s=14, alpha=.5)
            mm = dm.groupby("frac").final_acc.mean()
            ax.plot(mm.index * 100 + (i - 1) * 0.6, mm.values, "-o", color=c, ms=5, label=m)
        ax.axhline(d.pruned_acc.iloc[0], ls="--", color="black", lw=.8, label="after pruning, no fine-tuning")
        ax.set_title(f"{round(sp * 100)}% sparsity")
        ax.set_xlabel("data fraction (%)")
        ax.set_xticks([5, 10, 20])
        ax.grid(alpha=.3)
    axes[0].set_ylabel("test accuracy after 30 epochs (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Moderate sparsity: final accuracy (line = mean, dots = 3 seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(a.out, "moderate_acc.png"), dpi=180)


if __name__ == "__main__":
    main()
