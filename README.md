# creditrisk-paper-code
Code and results for "Governance-Ready Machine Learning for Credit Risk" (Ngetich, 2026).

## Reproduce
1. Download the UCI "Default of Credit Card Clients" data (.xls).
2. pip install pandas numpy scikit-learn imbalanced-learn xgboost shap xlrd
3. python credit_risk_experiment.py "path\to\default of credit card clients.xls"
4. python make_tables.py   (writes results/paper_tables.md)

Seed 42, 1,000 bootstrap resamples. Tag v2-results matches the paper.
