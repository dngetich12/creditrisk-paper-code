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
import tuning
import datasets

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


def one_rep(X, y, rep, tuned=False, n_iter=20):
    seed = BASE_SEED + rep
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.2, random_state=seed, stratify=y_tr)
    rows, bins, tp = [], [], []
    for smote in (False, True):
        Xf, yf = SMOTE(random_state=seed).fit_resample(X_fit, y_fit) if smote else (X_fit, y_fit)
        models = cre.make_models(seed)
        if tuned:
            for name in models:
                params, cv_auc = tuning.tune_model(name, X_fit, y_fit, smote, seed, n_iter)
                models[name] = tuning.build_tuned(name, params, seed)
                tp.append({"rep": rep, "smote": smote, "model": name, "cv_auc": cv_auc, **params})
        for name, model in models.items():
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
    return rows, bins, tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dataset", default="uci", choices=sorted(datasets.LOADERS))
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tuned", action="store_true", help="tune hyperparameters inside each repetition (fitting set only)")
    ap.add_argument("--n-iter", type=int, default=20, help="random-search configurations per model")
    a = ap.parse_args()
    out = Path("results") if a.dataset == "uci" else Path("results") / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    sfx = "_tuned" if a.tuned else ""
    f_rep, f_bin = out / f"repeats{sfx}.csv", out / f"reliability_bins{sfx}.csv"
    f_par = out / "tuned_params.csv"
    X, y = datasets.load_dataset(a.dataset, a.path)
    print(f"{a.dataset}: {len(X)} rows, {X.shape[1]} features, event rate {y.mean():.3f}")
    done = set()
    if a.resume and f_rep.exists():
        done = set(pd.read_csv(f_rep)["rep"].unique())
        print(f"resuming; {len(done)} repetitions already saved")
    elif f_rep.exists():
        f_rep.unlink()
        if a.tuned and f_par.exists():
            f_par.unlink()
        if f_bin.exists():
            f_bin.unlink()
    for rep in range(a.reps):
        if rep in done:
            continue
        t0 = time.time()
        rows, bins, tp = one_rep(X, y, rep, a.tuned, a.n_iter)
        if tp:
            pd.DataFrame(tp).to_csv(f_par, mode="a", header=not f_par.exists(), index=False)
        pd.DataFrame(rows).to_csv(f_rep, mode="a", header=not f_rep.exists(), index=False)
        pd.DataFrame(bins).to_csv(f_bin, mode="a", header=not f_bin.exists(), index=False)
        print(f"rep {rep + 1}/{a.reps} done in {time.time() - t0:.0f}s", flush=True)
    print("finished. Next: python summarize_repeats.py")


if __name__ == "__main__":
    main()
