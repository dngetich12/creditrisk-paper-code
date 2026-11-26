r"""Governance-ready credit-risk experiment on the UCI "Default of Credit Card Clients" data.

Rebuilds the paper's experiment from its description: three models (logistic regression,
random forest, XGBoost), SMOTE on training data only, Platt scaling fitted on a separate
calibration split (never on the test set), ROC-AUC and Brier score with bootstrap confidence
intervals, Brier decomposition, SHAP stability and PSI.

Run (PowerShell, project root):
    python credit_risk_experiment.py "C:\path\to\default_of_credit_card_clients.xls"

Writes results to ./results/ . Every number in a paper should come from this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_BOOT = 1000
N_BINS = 10
TARGET = "default payment next month"


def load(path):
    df = pd.read_excel(path, header=1)
    df = df.rename(columns={TARGET: "default"})
    return df.drop(columns=["ID"])


def make_models(seed):
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        "XGB": xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1,
                                 random_state=seed, verbosity=0),
    }


def platt_fit(scores, y):
    """Platt scaling: logistic regression of the label on the model's score (logit scale)."""
    z = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
    return LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y)


def platt_apply(cal, scores):
    z = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
    return cal.predict_proba(z.reshape(-1, 1))[:, 1]


def brier_decomposition(y, p, n_bins=N_BINS):
    """Murphy decomposition on equal-width bins: BS = REL - RES + UNC + within-bin term."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ybar = y.mean()
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rel = res = 0.0
    for k in range(n_bins):
        m = idx == k
        if not m.any():
            continue
        w = m.mean()
        rel += w * (p[m].mean() - y[m].mean()) ** 2
        res += w * (y[m].mean() - ybar) ** 2
    unc = ybar * (1 - ybar)
    bs = float(np.mean((p - y) ** 2))
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc,
            "binning_term": bs - (rel - res + unc)}


def boot_ci(y, p, fn, rng, n=N_BOOT):
    y = np.asarray(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def psi(expected, actual, n_bins=10):
    """Population stability index with bins from the reference (expected) quantiles."""
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(expected, qs)[0] / len(expected)
    a = np.histogram(actual, qs)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def run_variant(use_smote, X_fit, y_fit, X_cal, y_cal, X_te, y_te, rng):
    if use_smote:
        Xf, yf = SMOTE(random_state=SEED).fit_resample(X_fit, y_fit)
    else:
        Xf, yf = X_fit, y_fit
    rows, psi_rows = [], []
    for name, model in make_models(SEED).items():
        model.fit(Xf, yf)
        p_cal = model.predict_proba(X_cal)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        p_fit = model.predict_proba(X_fit)[:, 1]          # original (un-resampled) fit data
        cal = platt_fit(p_cal, y_cal)
        p_te_platt = platt_apply(cal, p_te)
        p_fit_platt = platt_apply(cal, p_fit)
        for label, p, ref in ((name, p_te, p_fit), (name + "+Platt", p_te_platt, p_fit_platt)):
            dec = brier_decomposition(y_te, p)
            auc = roc_auc_score(y_te, p)
            auc_ci = boot_ci(y_te, p, roc_auc_score, rng)
            bs_ci = boot_ci(y_te, p, brier_score_loss, rng)
            pr = average_precision_score(y_te, p)
            pr_ci = boot_ci(y_te, p, average_precision_score, rng)
            rows.append({"smote": use_smote, "model": label, "auc": auc,
                         "auc_lo": auc_ci[0], "auc_hi": auc_ci[1],
                         "prauc": pr, "prauc_lo": pr_ci[0], "prauc_hi": pr_ci[1], **dec,
                         "brier_lo": bs_ci[0], "brier_hi": bs_ci[1]})
            psi_rows.append({"smote": use_smote, "model": label, "psi_fit_vs_test": psi(ref, p)})
    return pd.DataFrame(rows), pd.DataFrame(psi_rows)


def shap_stability(X_fit, y_fit, X_eval, n_boot=30):
    """Coefficient of variation of mean |SHAP| per feature across bootstrap refits of XGBoost."""
    imp = []
    rng = np.random.default_rng(SEED)
    for b in range(n_boot):
        i = rng.integers(0, len(X_fit), len(X_fit))
        m = make_models(SEED + b + 1)["XGB"].fit(X_fit.iloc[i], y_fit.iloc[i])
        sv = shap.TreeExplainer(m).shap_values(X_eval)
        imp.append(np.abs(sv).mean(axis=0))
    imp = np.array(imp)
    out = pd.DataFrame({"feature": X_fit.columns, "mean_abs_shap": imp.mean(axis=0),
                        "cv": imp.std(axis=0, ddof=1) / imp.mean(axis=0)})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def main(path):
    out = Path("results")
    out.mkdir(exist_ok=True)
    df = load(path)
    X, y = df.drop(columns="default"), df["default"]
    print(f"{len(df)} rows, default rate {y.mean():.4f}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.2, random_state=SEED, stratify=y_tr)
    print(f"train {len(X_tr)} (fit {len(X_fit)} + calibration {len(X_cal)}), test {len(X_te)}")
    rng = np.random.default_rng(SEED)

    results, psis = [], []
    for use_smote in (True, False):
        tab, ps = run_variant(use_smote, X_fit, y_fit, X_cal, y_cal, X_te, y_te, rng)
        results.append(tab)
        psis.append(ps)
    res = pd.concat(results, ignore_index=True)
    psi_df = pd.concat(psis, ignore_index=True)
    res.to_csv(out / "metrics.csv", index=False)
    psi_df.to_csv(out / "psi.csv", index=False)

    sh = shap_stability(X_fit, y_fit, X_te.sample(1000, random_state=SEED))
    sh.to_csv(out / "shap_stability.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\nMETRICS (test set, n=%d)" % len(y_te))
    print(res.round(4).to_string(index=False))
    print("\nPSI (fit vs test scores)"); print(psi_df.round(4).to_string(index=False))
    print("\nSHAP stability (top 8)"); print(sh.head(8).round(3).to_string(index=False))
    json.dump({"seed": SEED, "n_boot": N_BOOT, "n_bins": N_BINS, "n_train": len(X_tr),
               "n_fit": len(X_fit), "n_cal": len(X_cal), "n_test": len(X_te)},
              open(out / "settings.json", "w"), indent=2)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
