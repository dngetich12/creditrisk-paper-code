r"""Compare default vs tuned hyperparameters on the repetitions both runs share.

Run:  python compare_tuned.py
Reads results/repeats.csv (defaults) and results/repeats_tuned.csv; writes results/tuned_vs_default.md.
Paired differences (tuned minus default) use the Nadeau-Bengio corrected resampled t-test.
"""
import numpy as np
import pandas as pd
from scipy import stats

d0 = pd.read_csv("results/repeats.csv")
d1 = pd.read_csv("results/repeats_tuned.csv")
reps = sorted(set(d0.rep) & set(d1.rep))
n = len(reps)
if n < 3:
    raise SystemExit(f"Need at least 3 shared repetitions, found {n}.")
ratio = d0.n_test.iloc[0] / d0.n_fit.iloc[0]
lines = [f"Default vs tuned hyperparameters: {n} shared repetitions (tuned minus default; "
         "Nadeau-Bengio corrected 95% CI)\n",
         "| Variant | Model | Metric | Default mean | Tuned mean | Difference | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
for smote, sname in ((False, "No SMOTE"), (True, "SMOTE")):
    for m in ("LR", "RF", "XGB", "XGB+Platt"):
        for met in ("auc", "brier"):
            a = d0[(d0.smote == smote) & (d0.model == m) & d0.rep.isin(reps)].sort_values("rep")[met].to_numpy()
            b = d1[(d1.smote == smote) & (d1.model == m) & d1.rep.isin(reps)].sort_values("rep")[met].to_numpy()
            diff = b - a
            se = diff.std(ddof=1) * np.sqrt(1 / n + ratio)
            t = diff.mean() / se if se > 0 else 0.0
            p = 2 * stats.t.sf(abs(t), n - 1)
            h = stats.t.ppf(0.975, n - 1) * se
            lines.append(f"| {sname} | {m} | {met} | {a.mean():.4f} | {b.mean():.4f} | {diff.mean():+.4f} | "
                         f"[{diff.mean() - h:+.4f}, {diff.mean() + h:+.4f}] | {p:.3g} |")
open("results/tuned_vs_default.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
