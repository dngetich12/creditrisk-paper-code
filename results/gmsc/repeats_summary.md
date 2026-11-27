Repeated-pipeline results: 30 repetitions of the full pipeline (stratified random 80/20 splits, seeds 1000-1029).


Table R1a. A. No resampling: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.806 (0.009) | 0.299 (0.013) | 0.056 (0.001) | 0.002 (0.000) | 0.008 (0.001) | 0.000 (0.000) |
| LR + Platt | 0.806 (0.009) | 0.299 (0.013) | 0.056 (0.000) | 0.002 (0.000) | 0.008 (0.001) | 0.000 (0.000) |
| Random Forest | 0.859 (0.003) | 0.392 (0.012) | 0.049 (0.000) | 0.000 (0.000) | 0.013 (0.001) | 0.009 (0.002) |
| RF + Platt | 0.859 (0.003) | 0.392 (0.012) | 0.049 (0.000) | 0.000 (0.000) | 0.013 (0.001) | 0.009 (0.002) |
| XGBoost | 0.866 (0.003) | 0.402 (0.012) | 0.049 (0.001) | 0.000 (0.000) | 0.013 (0.001) | 0.000 (0.000) |
| XGBoost + Platt | 0.866 (0.003) | 0.402 (0.012) | 0.049 (0.001) | 0.000 (0.000) | 0.013 (0.001) | 0.000 (0.000) |

Table R1b. B. SMOTE on fitting data: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.850 (0.004) | 0.349 (0.011) | 0.153 (0.001) | 0.102 (0.001) | 0.012 (0.000) | 0.000 (0.000) |
| LR + Platt | 0.850 (0.004) | 0.346 (0.011) | 0.054 (0.000) | 0.003 (0.000) | 0.011 (0.001) | 0.000 (0.000) |
| Random Forest | 0.847 (0.004) | 0.351 (0.011) | 0.065 (0.001) | 0.014 (0.000) | 0.011 (0.000) | 0.016 (0.002) |
| RF + Platt | 0.847 (0.004) | 0.351 (0.011) | 0.051 (0.000) | 0.000 (0.000) | 0.011 (0.000) | 0.016 (0.002) |
| XGBoost | 0.847 (0.004) | 0.357 (0.014) | 0.066 (0.001) | 0.014 (0.001) | 0.011 (0.001) | 0.000 (0.000) |
| XGBoost + Platt | 0.847 (0.004) | 0.357 (0.014) | 0.051 (0.001) | 0.000 (0.000) | 0.011 (0.001) | 0.000 (0.000) |

Table R2. Paired contrasts (mean difference across repetitions, 95% CI and p from the Nadeau-Bengio corrected resampled t-test)

| Contrast | Metric | Mean difference | 95% CI | p |
|---|---|---|---|---|
| XGBoost: SMOTE minus no SMOTE | auc | -0.0190 | [-0.0222, -0.0158] | 5.97e-13 |
| XGBoost: SMOTE minus no SMOTE | brier | +0.0166 | [+0.0156, +0.0175] | 1.05e-25 |
| RF: SMOTE minus no SMOTE | auc | -0.0121 | [-0.0150, -0.0092] | 1.95e-09 |
| LR: SMOTE minus no SMOTE | auc | +0.0447 | [+0.0350, +0.0545] | 2.72e-10 |
| XGBoost, SMOTE: Platt minus raw | brier | -0.0144 | [-0.0151, -0.0137] | 2.66e-27 |
| XGBoost, SMOTE: Platt minus raw | reliability | -0.0141 | [-0.0148, -0.0134] | 2.83e-27 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | brier | +0.0022 | [+0.0018, +0.0026] | 7.13e-13 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | resolution | -0.0019 | [-0.0023, -0.0016] | 8.24e-12 |
| XGBoost, no SMOTE: Platt minus raw | brier | +0.0000 | [-0.0000, +0.0000] | 0.97 |
| XGBoost minus RF, no SMOTE | auc | +0.0068 | [+0.0053, +0.0084] | 5.28e-10 |
| XGBoost minus RF, SMOTE | auc | -0.0000 | [-0.0027, +0.0026] | 0.974 |
| XGBoost minus LR, no SMOTE | auc | +0.0600 | [+0.0494, +0.0706] | 2.16e-12 |
| LR: SMOTE minus no SMOTE | brier | +0.0969 | [+0.0955, +0.0983] | 7.6e-43 |
| LR: SMOTE minus no SMOTE | reliability | +0.0993 | [+0.0980, +0.1007] | 1.17e-43 |
| LR, SMOTE: Platt minus raw | brier | -0.0992 | [-0.1006, -0.0977] | 1.49e-42 |
| RF: SMOTE minus no SMOTE | brier | +0.0159 | [+0.0152, +0.0165] | 1.05e-29 |
| RF: SMOTE minus no SMOTE | reliability | +0.0137 | [+0.0131, +0.0142] | 5.52e-30 |
| RF, SMOTE: Platt minus raw | brier | -0.0139 | [-0.0144, -0.0133] | 7.29e-30 |
| XGBoost: SMOTE minus no SMOTE | reliability | +0.0142 | [+0.0135, +0.0150] | 8.27e-27 |