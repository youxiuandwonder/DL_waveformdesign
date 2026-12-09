"""Produce the paired effect and orthogonality diagnostics for the audit bundle."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results/ntn_v3")


def read(name):
    return json.loads((ROOT/name).read_text())


def effect_figure():
    native = read("optimization/native-confirmation.json")
    phase4 = read("phase4-statistics.json")
    effects = []
    for row in native["statistics"]:
        key = "T4_minus_cp" if "T4_minus_cp" in row["comparisons"] else "T4_adapt_minus_CP"
        if key not in row["comparisons"]:
            key = next(k for k in row["comparisons"] if k.lower().startswith("t4") and k.lower().endswith("cp"))
        metrics = row["comparisons"][key]
        effects.append((f"T4 vs CP  ·  {row['receiver']}, {row['snr_db']} dB",metrics["mean"],
                        metrics["simultaneous_interval"],"oracle"))
    keys = (("native_R4_T5_joint_vs_R0_first","T5 joint vs sequential  ·  R4, 10 dB","oracle"),
            ("synthetic_R4c_lagged_T4_vs_fixed", "Lagged T4 vs fixed  ·  R4c, 15 dB","lagged"),
            ("synthetic_R5_lagged_T4_vs_fixed", "Lagged T4 vs fixed  ·  R5, 15 dB","lagged"))
    for key,label,kind in keys:
        row = phase4["comparisons"][key]
        effects.append((label,row["mean_ser_gain"],row["interval"],kind))
    fig, ax = plt.subplots(figsize=(9.2,4.8),layout="constrained")
    fig.suptitle("Transmit waveform gains depend on the baseline and CSI timing",fontsize=15,weight="bold")
    categories = {"oracle":"#235c78","lagged":"#b45335"}
    for i,(label,mean,(lo,hi),kind) in enumerate(effects):
        ax.errorbar(mean*100,i,xerr=[[100*(mean-lo)],[100*(hi-mean)]],
                    fmt="o",capsize=3,color=categories[kind],ms=5,zorder=3)
    ax.axvline(0, color="#333333",lw=1)
    floor = ax.axvline(.2,ls="--",color="#657681",lw=1.2,label="0.20 pp target")
    ax.set_xlabel("SER reduction relative to labelled baseline (percentage points)")
    ax.set_yticks(np.arange(len(effects)),[v[0] for v in effects])
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(handles=[floor],loc="lower right",frameon=False)
    return fig


def orthogonality_figure():
    entries = read("orthogonality/results.json")
    fig, axes = plt.subplots(1,2,figsize=(9.2,4.1),layout="constrained")
    fig.suptitle("Changing the transmit basis keeps covariance fixed",fontsize=15,weight="bold")
    for case in entries["cases"]:
        matched = [r for r in case["rows"] if r["path"]=="gram_diagonal_basis" and
                   r["rx"]=="matched_support_lmmse"]
        cap = case["original_case"].split("-")[4]
        color = {"R1":"#b45335","R2":"#1f785d","R5":"#235c78"}[cap]
        ax = axes[0] if cap=="R1" else axes[1]
        start = 100*matched[0]["ser"]
        ax.plot([r["amount"] for r in matched],[100*r["ser"]-start for r in matched],
                marker="o",ms=3,color=color,label=cap,
                ls="-" if "-largest-" in case["original_case"] else "--")
    for i,(ax, heading) in enumerate(zip(axes,("Local receiver support","Wider receiver support"))):
        ax.set_title(heading)
        ax.set_xlabel("Fraction along the right-unitary path")
        if i == 0:
            ax.set_ylabel("SER increase from CP (percentage points)")
        ax.axhline(0,color="#333333",lw=1)
        ax.grid(alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        by_cap = dict(zip(labels,handles))
        ax.legend(by_cap.values(),by_cap.keys(),frameon=False,loc="best")
    return fig


def main():
    for filename, draw in (("baseline_effects.png", effect_figure),
                           ("orthogonality_controls.png", orthogonality_figure)):
        fig = draw()
        fig.savefig(ROOT/filename,dpi=175,bbox_inches="tight")
        plt.close(fig)


if __name__=="__main__":
    main()
