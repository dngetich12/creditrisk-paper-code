r"""Dataset loaders. Each returns (X, y) with y = 1 for the adverse outcome (default / bad credit).

uci    : UCI Default of Credit Card Clients (Yeh and Lien 2009), 30,000 rows, 23 predictors.
german : UCI Statlog (German Credit Data), 1,000 rows, 20 attributes (13 categorical, one-hot encoded).
         Source file: german.data (space-separated, no header; last column 1 = good, 2 = bad).
All original attributes are kept, including demographic ones, as in the source data (see DATA.md).
"""
import pandas as pd

import credit_risk_experiment as cre

GERMAN_COLS = ["checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
               "savings", "employment_since", "installment_rate", "personal_status_sex", "other_debtors",
               "residence_since", "property", "age", "other_installment_plans", "housing",
               "existing_credits", "job", "liable_people", "telephone", "foreign_worker", "target"]


def load_uci(path):
    df = cre.load(path)
    return df.drop(columns="default"), df["default"]


def load_german(path):
    d = pd.read_csv(path, sep=r"\s+", header=None, names=GERMAN_COLS)
    y = (d["target"] == 2).astype(int)
    X = pd.get_dummies(d.drop(columns="target"), dtype=float)
    X.columns = [c.replace(" ", "_") for c in X.columns]
    return X, y


LOADERS = {"uci": load_uci, "german": load_german}


def load_dataset(name, path):
    return LOADERS[name](path)
