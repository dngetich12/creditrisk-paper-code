Repeated-pipeline results: 10 repetitions of the full pipeline (stratified random 80/20 splits, seeds 1000-1009).


Table R1a. A. No resampling: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.722 (0.006) | 0.504 (0.010) | 0.145 (0.001) | 0.004 (0.000) | 0.031 (0.001) | 0.002 (0.001) |
| LR + Platt | 0.722 (0.006) | 0.504 (0.010) | 0.145 (0.001) | 0.004 (0.001) | 0.031 (0.001) | 0.002 (0.001) |
| Random Forest | 0.781 (0.010) | 0.557 (0.011) | 0.135 (0.002) | 0.000 (0.000) | 0.037 (0.002) | 0.005 (0.003) |
| RF + Platt | 0.781 (0.010) | 0.557 (0.011) | 0.135 (0.002) | 0.000 (0.000) | 0.037 (0.002) | 0.005 (0.003) |
| XGBoost | 0.782 (0.009) | 0.559 (0.010) | 0.134 (0.002) | 0.000 (0.000) | 0.038 (0.002) | 0.002 (0.001) |
| XGBoost + Platt | 0.782 (0.009) | 0.559 (0.010) | 0.134 (0.002) | 0.000 (0.000) | 0.038 (0.002) | 0.002 (0.001) |

Table R1b. B. SMOTE on fitting data: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.701 (0.005) | 0.452 (0.010) | 0.202 (0.002) | 0.051 (0.002) | 0.021 (0.001) | 0.002 (0.001) |
| LR + Platt | 0.701 (0.005) | 0.452 (0.010) | 0.153 (0.001) | 0.002 (0.000) | 0.021 (0.001) | 0.002 (0.001) |
| Random Forest | 0.765 (0.007) | 0.517 (0.011) | 0.167 (0.006) | 0.027 (0.005) | 0.032 (0.001) | 0.006 (0.004) |
| RF + Platt | 0.765 (0.007) | 0.517 (0.011) | 0.141 (0.002) | 0.000 (0.000) | 0.032 (0.001) | 0.006 (0.004) |
| XGBoost | 0.757 (0.005) | 0.512 (0.010) | 0.168 (0.005) | 0.026 (0.005) | 0.030 (0.001) | 0.003 (0.001) |
| XGBoost + Platt | 0.757 (0.005) | 0.512 (0.010) | 0.142 (0.001) | 0.000 (0.000) | 0.030 (0.001) | 0.003 (0.001) |

Table R2. Paired contrasts (mean difference across repetitions, 95% CI and p from the Nadeau-Bengio corrected resampled t-test)

| Contrast | Metric | Mean difference | 95% CI | p |
|---|---|---|---|---|
| XGBoost: SMOTE minus no SMOTE | auc | -0.0256 | [-0.0345, -0.0166] | 0.000121 |
| XGBoost: SMOTE minus no SMOTE | brier | +0.0338 | [+0.0261, +0.0415] | 3.75e-06 |
| RF: SMOTE minus no SMOTE | auc | -0.0159 | [-0.0219, -0.0099] | 0.000207 |
| LR: SMOTE minus no SMOTE | auc | -0.0216 | [-0.0272, -0.0160] | 1.08e-05 |
| XGBoost, SMOTE: Platt minus raw | brier | -0.0261 | [-0.0337, -0.0185] | 2.75e-05 |
| XGBoost, SMOTE: Platt minus raw | reliability | -0.0260 | [-0.0336, -0.0184] | 2.89e-05 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | brier | +0.0077 | [+0.0059, +0.0096] | 5.68e-06 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | resolution | -0.0076 | [-0.0093, -0.0058] | 3.94e-06 |
| XGBoost, no SMOTE: Platt minus raw | brier | -0.0000 | [-0.0002, +0.0001] | 0.523 |
| XGBoost minus RF, no SMOTE | auc | +0.0019 | [-0.0015, +0.0054] | 0.241 |
| XGBoost minus RF, SMOTE | auc | -0.0077 | [-0.0134, -0.0021] | 0.0131 |
| XGBoost minus LR, no SMOTE | auc | +0.0602 | [+0.0517, +0.0687] | 6.34e-08 |