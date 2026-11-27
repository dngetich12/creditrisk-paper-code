"""Figures for the paper, built from results/*.csv. Run: python make_figures.py   (needs matplotlib)
Writes figures/fig1_reliability, fig2_comparison, fig3_shap, fig4_psi as .png and .pdf.
Colours: Okabe-Ito (colour-blind safe); every series also differs by marker or line style."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, VERM, GREEN, INK, GRID = "#0072B2", "#D55E00", "#009E73", "#222222", "#DDDDDD"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150})
out = Path("figures"); out.mkdir(exist_ok=True)
r = pd.read_csv("results/repeats.csv")
rel = pd.read_csv("results/reliability_summary.csv")
sh = pd.read_csv("results/shap_stability.csv")
R = r["rep"].nunique()
NAMES = {"LR": "Logistic Regression", "LR+Platt": "LR + Platt", "RF": "Random Forest", "RF+Platt": "RF + Platt",
         "XGB": "XGBoost", "XGB+Platt": "XGBoost + Platt"}


def save(fig, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# Fig 1: reliability diagram (pooled over repetitions)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True)
style = {"LR": (BLUE, "o", "-"), "RF": (GREEN, "s", "-"), "XGB": (VERM, "^", "-"), "XGB+Platt": (INK, "D", "--")}
for ax, (flag, title) in zip(axes, ((False, "A. No resampling"), (True, "B. SMOTE on fitting data"))):
    ax.plot([0, 1], [0, 1], color="#888888", lw=1, ls=":", label="Perfect calibration")
    for k, (c, mk, ls) in style.items():
        g = rel[(rel.smote == flag) & (rel.model == k)].sort_values("bin")
        g = g[g.n >= 50]
        ax.plot(g.mean_pred, g.obs_rate, color=c, marker=mk, ms=4.5, lw=1.4, ls=ls, label=NAMES[k])
    ax.set_title(title, loc="left", fontsize=10); ax.set_xlabel("Mean predicted probability")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes[0].set_ylabel("Observed default rate")
axes[0].legend(loc="upper left", fontsize=8)
fig.tight_layout(); save(fig, "fig1_reliability")


# Fig 2: discrimination and Brier, mean +/- SD across repetitions
def dots(ax, metric, models, xlabel):
    y0 = np.arange(len(models))[::-1]
    for flag, c, mk, off, lab in ((False, BLUE, "o", 0.12, "No resampling"), (True, VERM, "D", -0.12, "SMOTE")):
        s = r[r.smote == flag].groupby("model")[metric].agg(["mean", "std"]).loc[models]
        ax.errorbar(s["mean"], y0 + off, xerr=s["std"], fmt=mk, color=c, ms=5, lw=1.2, capsize=2, label=lab)
    ax.set_yticks(y0); ax.set_yticklabels([NAMES[m] for m in models]); ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
dots(axes[0], "auc", ["LR", "RF", "XGB"], "ROC-AUC (mean ± SD)")
dots(axes[1], "brier", list(NAMES), "Brier score (mean ± SD; lower is better)")
axes[0].set_title("A. Discrimination", loc="left", fontsize=10); axes[1].set_title("B. Calibration and accuracy", loc="left", fontsize=10)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.06))
fig.text(0.01, -0.03, f"{R} repetitions of the full pipeline (random stratified 80/20 splits).", fontsize=7.5)
fig.tight_layout(); save(fig, "fig2_comparison")

# Fig 3: SHAP importance and its stability
top = sh.sort_values("mean_abs_shap", ascending=False).head(10).iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
axes[0].barh(top.feature, top.mean_abs_shap, color=BLUE, height=0.6)
axes[0].set_xlabel("Mean |SHAP|"); axes[0].set_title("A. Importance", loc="left", fontsize=10)
axes[1].barh(top.feature, top.cv, color=VERM, height=0.6)
axes[1].axvline(0.20, color=INK, lw=1, ls="--"); axes[1].text(0.205, 0.0, "CV = 0.20 (illustrative)", fontsize=7.5, va="bottom")
axes[1].set_xlabel("Coefficient of variation across 30 refits"); axes[1].set_title("B. Instability", loc="left", fontsize=10)
for a in axes: a.grid(axis="y", visible=False)
fig.tight_layout(); save(fig, "fig3_shap")

# Fig 4: PSI between fitting and test scores
fig, ax = plt.subplots(figsize=(5.2, 2.6))
models = ["LR", "RF", "XGB"]; y0 = np.arange(3)[::-1]
for flag, c, mk, off, lab in ((False, BLUE, "o", 0.12, "No resampling"), (True, VERM, "D", -0.12, "SMOTE")):
    s = r[r.smote == flag].groupby("model")["psi"].agg(["mean", "std"]).loc[models]
    ax.errorbar(s["mean"], y0 + off, xerr=s["std"], fmt=mk, color=c, ms=5, lw=1.2, capsize=2, label=lab)
xmax = max(0.30, float((r.groupby(["smote", "model"])["psi"].agg(["mean", "std"]).eval("mean + std")).max()) * 1.1)
ax.axvline(0.10, color=INK, ls="--", lw=1); ax.axvline(0.25, color=INK, ls=":", lw=1)
ax.set_yticks(y0); ax.set_yticklabels([NAMES[m] for m in models]); ax.set_xlim(0, xmax); ax.set_ylim(-0.5, 2.5)
ax.set_xlabel("PSI, fitting vs test scores (mean ± SD)"); ax.grid(axis="y", visible=False)
ax.set_xticks(sorted(set(list(np.arange(0, xmax + 0.001, 0.05).round(2)) + [0.10, 0.25])))
ax.text(0.102, -0.45, "0.10 stable / moderate", fontsize=7, va="bottom"); ax.text(0.252, -0.45, "0.25 significant", fontsize=7, va="bottom")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
fig.tight_layout(); save(fig, "fig4_psi")
print("Wrote figures/:", ", ".join(sorted(p.name for p in out.glob("*.png"))))
