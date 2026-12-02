# creditrisk-paper-code

[![tests](https://github.com/dngetich12/creditrisk-paper-code/actions/workflows/tests.yml/badge.svg)](https://github.com/dngetich12/creditrisk-paper-code/actions/workflows/tests.yml)

Code and results for *Governance-Ready Machine Learning for Credit Risk: SMOTE, Calibration and Explanation Stability* (Ngetich, 2026, working paper).

The code compares logistic regression, random forest and XGBoost on three public credit datasets (UCI Default of Credit Card Clients, Give Me Some Credit, German Credit), with and without SMOTE and Platt scaling. It reports ROC-AUC, PR-AUC, Brier score and its decomposition, explanation stability (bootstrap refits of SHAP or coefficient importance, for all three models) and PSI. The whole pipeline is repeated on many random splits, and paired contrasts use the Nadeau-Bengio corrected resampled t-test.

## Reproduce
1. Download the data you need; see [DATA.md](DATA.md) for sources, licences and preparation. Data files are not in this repository.
2. Install dependencies (Python 3.10+): `pip install -r requirements.txt`
3. Reference split on the UCI card data (a few minutes):
   `python credit_risk_experiment.py "path\to\default of credit card clients.xls"` then `python make_tables.py`
4. Repeated-pipeline analysis (writes `results/` for UCI, `results/<dataset>/` otherwise):
   ```
   python repeated_pipeline.py "<uci .xls>" --reps 30
   python repeated_pipeline.py "<cs-training.csv>" --dataset gmsc --reps 30
   python repeated_pipeline.py "<german.data>" --dataset german --reps 100
   python summarize_repeats.py                     # UCI
   python summarize_repeats.py --dir results/gmsc
   python summarize_repeats.py --dir results/german
   ```
5. Hyperparameter-tuning robustness (UCI, 10 repetitions, about 7 minutes each on a laptop):
   ```
   python repeated_pipeline.py "<uci .xls>" --reps 10 --tuned --n-iter 20
   python summarize_repeats.py --tuned
   python compare_tuned.py
   ```
6. Explanation stability for LR, RF and XGBoost (30 bootstrap refits; use `--n-boot 10` for Give Me Some Credit, where random-forest SHAP takes about 40 minutes for 10 refits):
   ```
   python explanation_stability.py "<uci .xls>" --dataset uci
   python explanation_stability.py "<german.data>" --dataset german
   python explanation_stability.py "<cs-training.csv>" --dataset gmsc --n-boot 10
   ```
7. Figures: `python make_figures.py`. Tests: `python -m pytest -q`.

Settings: seed 42 for the reference split; seeds 1000 and up for repetitions; 1,000 bootstrap resamples; 30 bootstrap refits for explanation stability (10 on Give Me Some Credit). The tag `v4.1-results` matches the paper (version 4.1); `v4-results` is the earlier version without the cross-model explanation analysis. Numbers can differ in the third decimal across machines and library versions; the committed `results/` files are the ones the paper reports.

## What the tests check
Platt scaling leaves AUC unchanged; it repairs a deliberately miscalibrated score; the Brier decomposition is exact for bin-constant forecasts; PSI is zero for identical samples; bootstrap intervals bracket the point estimate; the SHAP stability routine ranks an informative feature first.

## Limitations
Three public datasets (one very small); random, not out-of-time, holdouts; explanation stability measured through global importance only (coefficient-based for LR, SHAP for the tree models); tuning examined on the UCI data only; SMOTE applied to one-hot columns on German Credit (SMOTE-NC would be more appropriate). See the paper, Section 5.2.

## AI assistance
This work combines AI-assisted development (Anthropic's Claude, used for writing and debugging code, producing tables and figures, and drafting and editing text) with author-directed research. The author chose the research question and scope, directed the evaluation design, ran every experiment and test on their own machine, independently checked the findings, and is responsible for all results and claims.

## Licence
Code: MIT (see LICENSE). Data: see DATA.md; each dataset keeps its own terms.
