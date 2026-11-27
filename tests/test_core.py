"""Unit tests for the metric functions used in the paper. Run: python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import credit_risk_experiment as cre


def _scores(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.22, n)
    s = np.clip(0.22 + 0.25 * (y - 0.22) + rng.normal(0, 0.12, n), 0.01, 0.99)
    return y, s


def test_platt_is_monotone_and_leaves_auc_unchanged():
    y, s = _scores()
    cal = cre.platt_fit(s, y)
    p = cre.platt_apply(cal, s)
    assert roc_auc_score(y, p) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_platt_repairs_miscalibration():
    y, s = _scores()
    distorted = np.clip(s + 0.25, 0, 0.999)           # systematically overstated risk
    cal = cre.platt_fit(distorted, y)
    before = cre.brier_decomposition(y, distorted)["reliability"]
    after = cre.brier_decomposition(y, cre.platt_apply(cal, distorted))["reliability"]
    assert after < before / 10


def test_brier_identity_exact_when_forecasts_constant_within_bins():
    rng = np.random.default_rng(1)
    p = rng.choice(np.arange(0.05, 1.0, 0.1), 5000)    # bin centres, so no within-bin variance
    y = rng.binomial(1, p)
    d = cre.brier_decomposition(y, p)
    assert d["brier"] == pytest.approx(d["reliability"] - d["resolution"] + d["uncertainty"], abs=1e-12)
    assert abs(d["binning_term"]) < 1e-12


def test_brier_identity_holds_approximately_for_continuous_forecasts():
    y, s = _scores()
    d = cre.brier_decomposition(y, s)
    assert abs(d["binning_term"]) < 0.005
    assert d["uncertainty"] == pytest.approx(y.mean() * (1 - y.mean()))
    assert d["reliability"] >= 0 and d["resolution"] >= 0


def test_psi_zero_for_identical_and_positive_for_shifted():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 20000)
    assert cre.psi(a, a) == pytest.approx(0, abs=1e-9)
    assert cre.psi(a, a + 1.0) > 0.25


def test_bootstrap_ci_brackets_point_estimate():
    y, s = _scores()
    lo, hi = cre.boot_ci(y, s, roc_auc_score, np.random.default_rng(3), n=200)
    assert lo < roc_auc_score(y, s) < hi


def test_shap_stability_output_shape():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + rng.normal(0, 1, 600) > 0.5).astype(int))
    out = cre.shap_stability(X, y, X.iloc[:100], n_boot=3)
    assert list(out.columns) == ["feature", "mean_abs_shap", "cv"]
    assert len(out) == 4 and (out["cv"] >= 0).all()
    assert out.iloc[0]["feature"] == "a"               # the only informative feature ranks first


def test_load_drops_id_and_renames_target(tmp_path):
    f = tmp_path / "d.xlsx"
    raw = pd.DataFrame({"ID": [1, 2], "X1": [10, 20], "default payment next month": [0, 1]})
    with pd.ExcelWriter(f) as w:
        pd.DataFrame([["meta"] * 3]).to_excel(w, index=False, header=False, startrow=0)
        raw.to_excel(w, index=False, startrow=1)
    df = cre.load(f)
    assert "ID" not in df and "default" in df and list(df["default"]) == [0, 1]
