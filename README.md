# creditrisk-paper-code

Code and results for *Governance-Ready Machine Learning for Credit Risk: SMOTE, Calibration and Explanation Stability* (Ngetich, 2026, SSRN working paper).

The code compares logistic regression, random forest and XGBoost on the UCI Default of Credit Card Clients data, with and without SMOTE and Platt scaling, and reports ROC-AUC, PR-AUC, Brier score and its decomposition, SHAP importance stability and PSI.

## Reproduce
1. Download the UCI data (`.xls`); see [DATA.md](DATA.md) for source and licence.
2. Install dependencies (Python 3.10+): `pip install -r requirements.txt`
   For an exact environment: `pip install -r requirements-lock.txt`
3. Run the experiment (a few minutes): `python credit_risk_experiment.py "path\to\default of credit card clients.xls"`
4. Build the tables: `python make_tables.py`. This writes `results/paper_tables.md` and `results/tables.tex` (LaTeX rows used in the paper).
5. Run the tests: `python -m pytest -q`

Settings: seed 42, 1,000 bootstrap resamples, 30 bootstrap refits for SHAP stability. Tag `v2-results` matches the paper. Results are in `results/`.

## What the tests check
Platt scaling leaves AUC unchanged; it repairs a deliberately miscalibrated score; the Brier decomposition is exact for bin-constant forecasts; PSI is zero for identical samples; bootstrap intervals bracket the point estimate; the SHAP stability routine ranks an informative feature first.

## Limitations
One public cross-sectional dataset; random (not out-of-time) holdout; one hyperparameter setting per model. See the paper, Section 5.2.

## AI assistance
This code and the accompanying paper were developed with AI assistance (Anthropic's Claude). The author specified the research design, ran every experiment on their own machine and verified the results.

## Licence
Code: MIT (see LICENSE). Data: CC BY 4.0 (see DATA.md).
