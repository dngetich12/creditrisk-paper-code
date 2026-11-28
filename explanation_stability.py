r"""Explanation stability for all three models (LR, RF, XGBoost) on any of the three datasets.

For each model the fitting data are bootstrapped B times (default 30), the model is refitted
(default hyperparameters, no SMOTE, same settings as the main experiment) and a global importance
vector is computed on a FIXED evaluation sample of the test set:

    LR   : mean |coefficient x standardised feature|  (= mean |SHAP| for a linear model with
           independent features; computed directly)
    RF   : mean |SHAP| (TreeExplainer, class 1)
    XGB  : mean |SHAP| (TreeExplainer)

Stability measures (all across the B refits):
    cv_median / cv_top10   : coefficient of variation of the importance of each feature (median over
                             all features / median over the 10 most important features)
    spearman               : mean pairwise Spearman rank correlation of the importance vectors
    top5_jaccard           : mean pairwise Jaccard overlap of the top-5 feature sets
    top5_always            : features that are in the top 5 in every refit

This is explanation stability under resampling of the fitting data. It is NOT a causal or fairness
statement. Importance is a property of the fitted model, and correlated features (e.g. BILL_AMT1-6)
can trade importance with each other.

Run (PowerShell, project root):
    python explanation_stability.py .\uci_default.xls --dataset uci
    python explanation_stability.py .\german.data --dataset german
    python explanation_stability.py .\cs-training.csv --dataset gmsc

Writes results/<dataset>/explanation_stability_features.csv and explanation_stability_summary.csv
(UCI: results/ directly, like the other UCI files).
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

import credit_risk_experiment as cre
import datasets

SEED = 42
TOPK = 5


def importance(name, model, X_eval):
    if name == "LR":
        scaler, lr = model.steps[0][1], model.steps[1][1]
        z = scaler.transform(X_eval)
        return np.abs(z * lr.coef_.ravel()).mean(axis=0)
    sv = shap.TreeExplainer(model).shap_values(X_eval)
    if isinstance(sv, list):          # older shap: list of per-class arrays
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer shap: (n, features, classes)
        sv = sv[:, :, 1]
    return np.abs(sv).mean(axis=0)


def pair_stats(imp, top):
    rhos, jac = [], []
    sets = [set(np.argsort(-v)[:top]) for v in imp]
    for a, b in itertools.combinations(range(len(imp)), 2):
        rhos.append(spearmanr(imp[a], imp[b]).statistic)
        jac.append(len(sets[a] & sets[b]) / len(sets[a] | sets[b]))
    always = set.intersection(*sets)
    return float(np.mean(rhos)), float(np.mean(jac)), always


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dataset", choices=sorted(datasets.LOADERS), default="uci")
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--models", default="LR,RF,XGB")
    a = ap.parse_args()

    X, y = datasets.load_dataset(a.dataset, a.path)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.2, random_state=SEED, stratify=y_tr)
    X_eval = X_te.sample(min(a.eval_n, len(X_te)), random_state=SEED)
    print(f"{a.dataset}: fit {len(X_fit)}, eval sample {len(X_eval)}, {X.shape[1]} features, B={a.n_boot}")

    feats, summ = [], []
    for name in a.models.split(","):
        t0 = time.time()
        rng = np.random.default_rng(SEED)
        imp = []
        for b in range(a.n_boot):
            i = rng.integers(0, len(X_fit), len(X_fit))
            m = cre.make_models(SEED + b + 1)[name].fit(X_fit.iloc[i], y_fit.iloc[i])
            imp.append(importance(name, m, X_eval))
        imp = np.array(imp)
        mean, sd = imp.mean(axis=0), imp.std(axis=0, ddof=1)
        cv = sd / np.where(mean > 0, mean, np.nan)
        order = np.argsort(-mean)
        rho, jac, always = pair_stats(imp, TOPK)
        for r, j in enumerate(order):
            feats.append({"model": name, "rank": r + 1, "feature": X.columns[j],
                          "mean_abs_importance": mean[j], "cv": cv[j]})
        top10 = order[:10]
        summ.append({"model": name, "n_boot": a.n_boot, "cv_median_all": float(np.nanmedian(cv)),
                     "cv_median_top10": float(np.nanmedian(cv[top10])), "spearman": rho,
                     "top5_jaccard": jac, "top5_always": ";".join(X.columns[sorted(always)]),
                     "top5_mean_ranking": ";".join(X.columns[order[:TOPK]])})
        print(f"  {name}: {time.time() - t0:.0f}s  spearman {rho:.3f}  top5 jaccard {jac:.3f}  "
              f"cv(top10) {np.nanmedian(cv[top10]):.3f}")

    out = Path("results") if a.dataset == "uci" else Path("results") / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feats).to_csv(out / "explanation_stability_features.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(out / "explanation_stability_summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 80)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
