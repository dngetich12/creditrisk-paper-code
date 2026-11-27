"""Summarise results/repeats.csv: mean and SD across repetitions, paired contrasts with the
Nadeau-Bengio corrected resampled t-test, and aggregated reliability bins. Writes results/repeats_summary.md."""
import sys
import numpy as np
import pandas as pd
from scipy import stats

SFX = "_tuned" if "--tuned" in sys.argv else ""
DIR = sys.argv[sys.argv.index("--dir") + 1] if "--dir" in sys.argv else "results"
r = pd.read_csv(f"{DIR}/repeats{SFX}.csv")
bins = pd.read_csv(f"{DIR}/reliability_bins{SFX}.csv")
R = r["rep"].nunique()
ratio = (r["n_test"] / r["n_fit"]).iloc[0]
names = {"LR": "Logistic Regression", "LR+Platt": "LR + Platt", "RF": "Random Forest", "RF+Platt": "RF + Platt",
         "XGB": "XGBoost", "XGB+Platt": "XGBoost + Platt"}
order = list(names)
out = [f"Repeated-pipeline results: {R} repetitions of the full pipeline (stratified random 80/20 splits, "
       f"seeds {r.seed.min()}-{r.seed.max()}).\n"]

for flag, lab in ((False, "A. No resampling"), (True, "B. SMOTE on fitting data")):
    s = r[r.smote == flag]
    out += [f"\nTable R1{'a' if not flag else 'b'}. {lab}: mean (SD) across repetitions\n",
            "| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |", "|---|---|---|---|---|---|---|"]
    for k in order:
        g = s[s.model == k]
        f = lambda c, d=3: f"{g[c].mean():.{d}f} ({g[c].std(ddof=1):.{d}f})"
        out.append(f"| {names[k]} | {f('auc')} | {f('prauc')} | {f('brier')} | {f('reliability')} | {f('resolution')} | {f('psi')} |")


def contrast(label, a, b, metric):
    """a, b = (smote, model). Paired by repetition; Nadeau-Bengio corrected t (accounts for overlapping training sets)."""
    xa = r[(r.smote == a[0]) & (r.model == a[1])].set_index("rep")[metric]
    xb = r[(r.smote == b[0]) & (r.model == b[1])].set_index("rep")[metric]
    d = (xa - xb).dropna()
    n = len(d)
    se = d.std(ddof=1) * np.sqrt(1 / n + ratio)
    t = d.mean() / se
    p = 2 * stats.t.sf(abs(t), n - 1)
    h = stats.t.ppf(0.975, n - 1) * se
    return f"| {label} | {metric} | {d.mean():+.4f} | [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}] | {p:.3g} |"


C = [("XGBoost: SMOTE minus no SMOTE", (True, "XGB"), (False, "XGB"), "auc"),
     ("XGBoost: SMOTE minus no SMOTE", (True, "XGB"), (False, "XGB"), "brier"),
     ("RF: SMOTE minus no SMOTE", (True, "RF"), (False, "RF"), "auc"),
     ("LR: SMOTE minus no SMOTE", (True, "LR"), (False, "LR"), "auc"),
     ("XGBoost, SMOTE: Platt minus raw", (True, "XGB+Platt"), (True, "XGB"), "brier"),
     ("XGBoost, SMOTE: Platt minus raw", (True, "XGB+Platt"), (True, "XGB"), "reliability"),
     ("XGBoost: (SMOTE + Platt) minus (no SMOTE, raw)", (True, "XGB+Platt"), (False, "XGB"), "brier"),
     ("XGBoost: (SMOTE + Platt) minus (no SMOTE, raw)", (True, "XGB+Platt"), (False, "XGB"), "resolution"),
     ("XGBoost, no SMOTE: Platt minus raw", (False, "XGB+Platt"), (False, "XGB"), "brier"),
     ("XGBoost minus RF, no SMOTE", (False, "XGB"), (False, "RF"), "auc"),
     ("XGBoost minus RF, SMOTE", (True, "XGB"), (True, "RF"), "auc"),
     ("XGBoost minus LR, no SMOTE", (False, "XGB"), (False, "LR"), "auc"),
     ("LR: SMOTE minus no SMOTE", (True, "LR"), (False, "LR"), "brier"),
     ("LR: SMOTE minus no SMOTE", (True, "LR"), (False, "LR"), "reliability"),
     ("LR, SMOTE: Platt minus raw", (True, "LR+Platt"), (True, "LR"), "brier"),
     ("RF: SMOTE minus no SMOTE", (True, "RF"), (False, "RF"), "brier"),
     ("RF: SMOTE minus no SMOTE", (True, "RF"), (False, "RF"), "reliability"),
     ("RF, SMOTE: Platt minus raw", (True, "RF+Platt"), (True, "RF"), "brier"),
     ("XGBoost: SMOTE minus no SMOTE", (True, "XGB"), (False, "XGB"), "reliability")]
out += ["\nTable R2. Paired contrasts (mean difference across repetitions, 95% CI and p from the "
        "Nadeau-Bengio corrected resampled t-test)\n", "| Contrast | Metric | Mean difference | 95% CI | p |", "|---|---|---|---|---|"]
out += [contrast(*c) for c in C]

agg = (bins.groupby(["smote", "model", "bin"]).apply(
    lambda g: pd.Series({"n": g.n.sum(), "mean_pred": np.average(g.mean_pred, weights=g.n),
                         "obs_rate": np.average(g.obs_rate, weights=g.n)}), include_groups=False).reset_index())
agg.to_csv(f"{DIR}/reliability_summary{SFX}.csv", index=False)
open(f"{DIR}/repeats{SFX}_summary.md", "w").write("\n".join(out))
print("\n".join(out))
print(f"\nSaved {DIR}/repeats{SFX}_summary.md and {DIR}/reliability_summary{SFX}.csv")
