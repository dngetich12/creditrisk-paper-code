r"""Hyperparameter tuning used by repeated_pipeline.py --tuned.

Protocol (no test-set leakage): inside each repetition, every model is tuned ONLY on that repetition's
fitting set (19,200 rows), by randomised search with stratified 3-fold cross-validation, scored by
ROC-AUC. For the SMOTE variant, SMOTE is applied inside each CV training fold (imblearn pipeline), so the
validation folds are never resampled. The calibration set and the test set are never used for tuning.
Platt scaling is applied afterwards, exactly as in the untuned analysis.
"""
import numpy as np
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEARCH_SPACES = {
    "LR": {"C": loguniform(1e-3, 1e2)},
    "RF": {"n_estimators": [100, 200, 300], "max_depth": [None, 6, 10, 16],
           "min_samples_leaf": [1, 3, 5, 10, 20], "max_features": ["sqrt", 0.3, 0.5]},
    "XGB": {"n_estimators": [200, 300, 500], "max_depth": randint(2, 9),
            "learning_rate": loguniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": [1, 3, 5, 10],
            "reg_lambda": loguniform(0.1, 10)},
}


def _base(name, seed):
    if name == "LR":
        return LogisticRegression(max_iter=2000)
    if name == "RF":
        return RandomForestClassifier(n_jobs=-1, random_state=seed)
    return xgb.XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=seed, verbosity=0)


def tune_model(name, X_fit, y_fit, smote, seed, n_iter=20):
    """Return (best_params, cv_auc) for one model on the fitting set."""
    steps = []
    if smote:
        steps.append(("smote", SMOTE(random_state=seed)))
    if name == "LR":
        steps.append(("scale", StandardScaler()))
    steps.append(("model", _base(name, seed)))
    pipe = ImbPipeline(steps)
    space = {"model__" + k: v for k, v in SEARCH_SPACES[name].items()}
    n_iter = min(n_iter, 8) if name == "LR" else n_iter
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    rs = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring="roc_auc", cv=cv, random_state=seed,
                            n_jobs=1, refit=False)
    rs.fit(X_fit, y_fit)
    best = {k.replace("model__", ""): v for k, v in rs.best_params_.items()}
    return best, float(rs.best_score_)


def build_tuned(name, params, seed):
    """Fresh model with tuned parameters, mirroring credit_risk_experiment.make_models."""
    from sklearn.pipeline import make_pipeline
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    if name == "RF":
        return RandomForestClassifier(n_jobs=-1, random_state=seed, **params)
    return xgb.XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=seed, verbosity=0, **params)
