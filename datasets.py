r"""Dataset loaders. Each returns (X, y) with y = 1 for the adverse outcome (default / bad credit).

uci    : UCI Default of Credit Card Clients (Yeh and Lien 2009), 30,000 rows, 23 predictors.
gmsc   : Give Me Some Credit (Kaggle), 150,000 rows, 10 predictors + 2 missing indicators (see load_gmsc).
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


def load_gmsc(path):
    """Give Me Some Credit (Kaggle, cs-training.csv): 150,000 borrowers, target SeriousDlqin2yrs.

    Preparation uses fixed rules only (no statistics learned from the data), so nothing leaks between
    train and test:
      * drop the row index and the single record with age < 18;
      * MonthlyIncome and NumberOfDependents: missing -> 0 plus a 0/1 missing-indicator column;
      * the three past-due counts use 96 and 98 as codes; values above 20 are capped at 20;
      * heavy-tailed RevolvingUtilizationOfUnsecuredLines, DebtRatio, MonthlyIncome -> log(1 + x).
    """
    import numpy as np
    d = pd.read_csv(path).drop(columns=lambda_cols(path))
    d = d[d["age"] >= 18].reset_index(drop=True)
    y = d.pop("SeriousDlqin2yrs").astype(int)
    for c in ("MonthlyIncome", "NumberOfDependents"):
        d[c + "_missing"] = d[c].isna().astype(float)
        d[c] = d[c].fillna(0.0)
    for c in ("NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTimes90DaysLate",
              "NumberOfTime60-89DaysPastDueNotWorse"):
        d[c] = d[c].clip(upper=20)
    for c in ("RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"):
        d[c] = np.log1p(d[c])
    d.columns = [c.replace("-", "_") for c in d.columns]
    return d.astype(float), y


def lambda_cols(path):
    head = pd.read_csv(path, nrows=0).columns
    return [c for c in head if c.startswith("Unnamed")]


LOADERS = {"uci": load_uci, "german": load_german, "gmsc": load_gmsc}


def load_dataset(name, path):
    return LOADERS[name](path)
