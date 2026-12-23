#!/usr/bin/env python3
"""Generate publication-grade figures (PDF + 300 DPI PNG) for GTRO-Cal manuscript."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.datasets import make_classification

ROOT = Path("/content/gtro_cal_paper")
sys.path.insert(0, str(ROOT / "src"))
from gtro_cal import GTROOversampler

RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def save_fig(fig, stem: str):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def make_fig1_framework():
    fig, ax = plt.subplots(figsize=(10.2, 3.3))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    boxes = [
        (0.15, 0.75, 1.55, 1.8, "#E8F0FE", "#1A73E8",
         "1. Clinical\nTraining Fold\n\n• Fold-only scaler\n• Imputer + OHE\n• True prior $\\pi$"),
        (2.05, 0.75, 1.75, 1.8, "#E6F4EA", "#137333",
         "2. Reliability &\nFrontier Gate\n\n• kNN purity $p_i$\n• Rev-kNN $r_i$\n• $s_i = (p_i+r_i)/2$\n• $4s_i(1-s_i)+\\delta$"),
        (4.15, 0.75, 1.85, 1.8, "#FEF7E0", "#B06000",
         "3. Voronoi Trust-\nRegion Synthesis\n\n• Cap $\\rho d_i^{\\mathrm{maj}}/d_{ij}$\n• Safe half-space\n  ($\\rho \\leq 0.5$)\n• Binary projection"),
        (6.35, 0.75, 1.55, 1.8, "#F3E8FD", "#7627BB",
         "4. Model\nTraining\n\n• Balanced fold $\\tilde{\\mathcal{D}}$\n• Effective prior $\\tilde{\\pi}$\n• Any classifier\n  (LGBM/RF/LR)"),
        (8.25, 0.75, 1.80, 1.8, "#FCE8E6", "#C5221F",
         "5. Bayes Prior-\nShift Calibration\n\n• Exact log-odds\n  shift $\\tilde{\\pi} \\to \\pi$\n• Internal OOF F1\n  threshold $\\tau^*$"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.5, edgecolor=ec, facecolor=fc
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3, color="#202124")

    arrows = [(1.76, 2.00), (3.86, 4.10), (6.06, 6.30), (7.96, 8.20)]
    for x0, x1 in arrows:
        ax.annotate(
            "", xy=(x1, 1.65), xytext=(x0, 1.65),
            arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#3C4043")
        )

    ax.text(5.1, 2.95, "GTRO-Cal: Leak-Free Geometry-Guided Oversampling with Prior-Shift Calibration",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#202124")
    ax.text(5.1, 0.30,
            "All preprocessing, reliability scoring, synthesis, calibration shift, and threshold tuning execute strictly inside each CV training fold.",
            ha="center", va="center", fontsize=8.2, style="italic", color="#5F6368")
    save_fig(fig, "fig1_framework")


def make_fig2_geometry():
    rng = np.random.default_rng(7)
    # Create overlapping majority + minority main cluster + minority small disjunct + 2 noisy minority points
    X_maj = rng.normal(loc=[0.0, 0.0], scale=[1.35, 1.0], size=(180, 2))
    X_min_core = rng.normal(loc=[2.25, 0.4], scale=[0.55, 0.65], size=(20, 2))
    X_min_disj = rng.normal(loc=[-1.8, 2.1], scale=[0.30, 0.30], size=(6, 2))
    X_min_noise = np.array([[-0.3, -0.4], [0.2, 0.35]])
    X = np.vstack([X_maj, X_min_core, X_min_disj, X_min_noise])
    y = np.array([0] * len(X_maj) + [1] * (len(X_min_core) + len(X_min_disj) + len(X_min_noise)))

    samplers = [
        ("SMOTE (Unconstrained)", SMOTE(k_neighbors=5, random_state=42)),
        ("ADASYN (Boundary-Dense)", ADASYN(n_neighbors=5, random_state=42)),
        ("GTRO (Proposed, $\\rho=0.5$)", GTROOversampler(k_neighbors=5, rho=0.5, delta=0.15, noise_thresh=0.10, random_state=42)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), sharex=True, sharey=True)
    n_orig = len(y)
    for ax, (title, smp) in zip(axes, samplers):
        Xr, yr = smp.fit_resample(X, y)
        X_syn = Xr[n_orig:]
        ax.scatter(X_maj[:, 0], X_maj[:, 1], s=14, c="#9AA0A6", alpha=0.55, label="Majority (orig.)", linewidths=0)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=26, c="#1A73E8", marker="o", edgecolor="white", linewidth=0.4, label="Minority (orig.)")
        ax.scatter(X_syn[:, 0], X_syn[:, 1], s=20, c="#D93025", marker="^", alpha=0.65, label="Synthetic min.", linewidths=0)
        # Count synthetic samples whose nearest original point is majority (intrusion rate!)
        dists_maj = np.min(np.linalg.norm(X_syn[:, None, :] - X_maj[None, :, :], axis=2), axis=1)
        dists_min = np.min(np.linalg.norm(X_syn[:, None, :] - X[y == 1][None, :, :], axis=2), axis=1)
        intr_rate = 100.0 * np.mean(dists_maj < dists_min)
        ax.set_title(f"{title}\nIntrusion rate: {intr_rate:.1f}%", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Feature $x_1$")
        ax.grid(True, linestyle=":", alpha=0.35)
    axes[0].set_ylabel("Feature $x_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), frameon=False)
    plt.tight_layout()
    save_fig(fig, "fig2_synthetic_geometry")


def make_fig3_pareto():
    summary = pd.read_csv(RES / "summary_overall.csv")
    classifiers = ["LightGBM", "RF", "LR"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    method_order = [
        "GTRO-Cal", "SMOTE-Cal", "No-Resamp", "Cost-Sens",
        "SMOTE", "BorderlineSMOTE", "ADASYN", "SMOTE-ENN", "SMOTE-Tomek", "RUS",
    ]
    palette = {
        "GTRO-Cal": "#C5221F",
        "SMOTE-Cal": "#1A73E8",
        "No-Resamp": "#137333",
        "Cost-Sens": "#9334E6",
        "SMOTE": "#FB8C00",
        "BorderlineSMOTE": "#00897B",
        "ADASYN": "#E91E63",
        "SMOTE-ENN": "#546E7A",
        "SMOTE-Tomek": "#8D6E63",
        "RUS": "#795548",
    }
    markers = {
        "GTRO-Cal": "*", "SMOTE-Cal": "D", "No-Resamp": "s", "Cost-Sens": "^",
        "SMOTE": "o", "BorderlineSMOTE": "v", "ADASYN": "P", "SMOTE-ENN": "X",
        "SMOTE-Tomek": "p", "RUS": "h",
    }
    handles = []
    for ax, clf in zip(axes, classifiers):
        sub = summary[summary["classifier"] == clf].set_index("method")
        for m in method_order:
            row = sub.loc[m]
            is_prop = m == "GTRO-Cal"
            sc = ax.scatter(
                row["brier"], row["pr_auc"],
                s=175 if is_prop else 72,
                marker=markers[m],
                c=palette[m],
                edgecolor="black" if is_prop else "white",
                linewidth=0.8 if is_prop else 0.5,
                zorder=5 if is_prop else 3,
                label=m,
            )
            if clf == "LightGBM":
                handles.append(sc)
        ax.set_title(f"{clf}", fontweight="bold")
        ax.set_xlabel("Brier Score $\\downarrow$ (lower = better calibration)")
        ax.grid(True, linestyle=":", alpha=0.4)
    axes[0].set_ylabel("PR-AUC $\\uparrow$ (higher = better discrimination)")
    fig.legend(
        handles, method_order, loc="lower center", ncol=5,
        bbox_to_anchor=(0.5, -0.10), frameon=False, fontsize=8.0,
        handletextpad=0.4, columnspacing=1.3,
    )
    fig.suptitle(
        "Discrimination vs. Calibration Trade-Off Across 10 Healthcare Datasets (Top-Left = Ideal)",
        y=1.01, fontsize=10.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    save_fig(fig, "fig3_performance_calibration")


def make_fig4_ranks():
    st = json.loads((RES / "stat_tests.json").read_text())
    lgb = st["LightGBM"]
    metrics = [("pr_auc", "PR-AUC"), ("brier", "Brier Score"), ("ece", "ECE"), ("f1", "F1-Score"), ("gmean", "G-Mean")]
    fig, axes = plt.subplots(1, 5, figsize=(13.2, 3.2), sharey=False)
    for ax, (mkey, mlabel) in zip(axes, metrics):
        ranks = lgb[mkey]["mean_ranks"]
        items = sorted(ranks.items(), key=lambda kv: kv[1])
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        colors = ["#C5221F" if n == "GTRO-Cal" else "#5F6368" for n in names]
        y_pos = np.arange(len(names))
        ax.barh(y_pos, vals, color=colors, alpha=0.88, height=0.68)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Rank $\\downarrow$")
        p_f = lgb[mkey]["friedman_p"]
        p_str = "<1e-3" if p_f < 1e-3 else f"={p_f:.3f}"
        ax.set_title(f"{mlabel}\n(Friedman $p${p_str})", fontsize=8.8, fontweight="bold")
        for i, v in enumerate(vals):
            ax.text(v + 0.12, i, f"{v:.2f}", va="center", fontsize=6.6)
        ax.set_xlim(0, max(vals) + 1.9)
        ax.grid(axis="x", linestyle=":", alpha=0.35)
    fig.suptitle("Average Friedman Ranks (LightGBM, 10 Healthcare Datasets; 1 = Best)", y=1.04, fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "fig4_mean_ranks")


def make_fig5_ablation():
    abl = pd.read_csv(RES / "ablation_summary.csv")
    order = [
        "Full GTRO-Cal",
        "w/o rKNN Support",
        "w/o Frontier Kernel",
        "w/o Trust-Region",
        "w/o Binary Proj.",
        "w/o Prior-Shift Cal.",
        "w/o OOF Threshold",
    ]
    abl["variant"] = pd.Categorical(abl["variant"], categories=order, ordered=True)
    abl = abl.sort_values("variant")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))
    specs = [
        ("pr_auc", "PR-AUC $\\uparrow$", "#1A73E8"),
        ("f1", "F1-Score $\\uparrow$", "#137333"),
        ("brier", "Brier Score $\\downarrow$", "#C5221F"),
    ]
    x = np.arange(len(abl))
    for ax, (col, label, color) in zip(axes, specs):
        bars = ax.bar(x, abl[col], color=[color if i == 0 else "#9AA0A6" for i in range(len(x))], width=0.65)
        ax.set_xticks(x)
        ax.set_xticklabels(abl["variant"], rotation=32, ha="right", fontsize=7.6)
        ax.set_ylabel(label)
        ax.set_title(f"Ablation: {label}", fontsize=9.5, fontweight="bold")
        ymin, ymax = abl[col].min(), abl[col].max()
        pad = max(0.005, (ymax - ymin) * 0.35)
        ax.set_ylim(max(0.0, ymin - pad * 0.5), ymax + pad)
        for b, v in zip(bars, abl[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + pad * 0.08, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5, rotation=0)
        ax.grid(axis="y", linestyle=":", alpha=0.35)
    plt.tight_layout()
    save_fig(fig, "fig5_ablation")


if __name__ == "__main__":
    make_fig1_framework()
    make_fig2_geometry()
    if (RES / "summary_overall.csv").exists():
        make_fig3_pareto()
        make_fig4_ranks()
        make_fig5_ablation()
    else:
        print("Result CSVs not ready yet; generated Fig 1 and Fig 2.")
