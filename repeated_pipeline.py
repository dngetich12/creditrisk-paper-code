r"""Repeated-pipeline experiment: the WHOLE pipeline (split, SMOTE, fit, Platt, evaluate) is rerun on many
random stratified splits, so the spread reflects modelling uncertainty and not only test-set sampling.

Run (PowerShell, project root):
    python repeated_pipeline.py "C:\path\to\default of credit card clients.xls" --reps 30

Writes results/repeats.csv (one row per rep x variant x model) and results/reliability_bins.csv.
Safe to stop and restart: add --resume to skip repetitions already saved.
Then run: python summarize_repeats.py
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

import credit_risk_experiment as cre

BASE_SEED = 1000


def bins_table(y, p, rep, smote, label, n_bins=cre.N_BINS):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    out = []
    for k in range(n_bins):
        m = idx == k
        if m.any():
            out.append({"rep": rep, "smote": smote, "model": label, "bin": k, "n": int(m.sum()),
                        "mean_pred": p[m].mean(), "obs_rate": y[m].mean()})
    return out


def one_rep(X, y, rep):
    seed = BASE_SEED + rep
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.2, random_state=seed, stratify=y_tr)
    rows, bins = [], []
    for smote in (False, True):
        Xf, yf = SMOTE(random_state=seed).fit_resample(X_fit, y_fit) if smote else (X_fit, y_fit)
        for name, model in cre.make_models(seed).items():
            model.fit(Xf, yf)
            p_cal = model.predict_proba(X_cal)[:, 1]
            p_te = model.predict_proba(X_te)[:, 1]
            p_fit = model.predict_proba(X_fit)[:, 1]
            cal = cre.platt_fit(p_cal, y_cal)
            for label, p, ref in ((name, p_te, p_fit),
                                  (name + "+Platt", cre.platt_apply(cal, p_te), cre.platt_apply(cal, p_fit))):
                d = cre.brier_decomposition(y_te, p)
                rows.append({"rep": rep, "seed": seed, "smote": smote, "model": label,
                             "auc": roc_auc_score(y_te, p), "prauc": average_precision_score(y_te, p),
                             "brier": d["brier"], "reliability": d["reliability"],
                             "resolution": d["resolution"], "binning_term": d["binning_term"],
                             "psi": cre.psi(ref, p), "n_fit": len(X_fit), "n_test": len(X_te)})
                bins += bins_table(y_te, p, rep, smote, label)
    return rows, bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = Path("results"); out.mkdir(exist_ok=True)
    f_rep, f_bin = out / "repeats.csv", out / "reliability_bins.csv"
    df = cre.load(a.path)
    X, y = df.drop(columns="default"), df["default"]
    done = set()
    if a.resume and f_rep.exists():
        done = set(pd.read_csv(f_rep)["rep"].unique())
        print(f"resuming; {len(done)} repetitions already saved")
    elif f_rep.exists():
        f_rep.unlink()
        if f_bin.exists():
            f_bin.unlink()
    for rep in range(a.reps):
        if rep in done:
            continue
        t0 = time.time()
        rows, bins = one_rep(X, y, rep)
        pd.DataFrame(rows).to_csv(f_rep, mode="a", header=not f_rep.exists(), index=False)
        pd.DataFrame(bins).to_csv(f_bin, mode="a", header=not f_bin.exists(), index=False)
        print(f"rep {rep + 1}/{a.reps} done in {time.time() - t0:.0f}s", flush=True)
    print("finished. Next: python summarize_repeats.py")


if __name__ == "__main__":
    main()
