Repeated-pipeline results: 30 repetitions of the full pipeline (stratified random 80/20 splits, seeds 1000-1029).


Table R1a. A. No resampling: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.722 (0.006) | 0.506 (0.012) | 0.145 (0.001) | 0.004 (0.000) | 0.031 (0.002) | 0.002 (0.001) |
| LR + Platt | 0.722 (0.006) | 0.506 (0.012) | 0.145 (0.001) | 0.004 (0.001) | 0.031 (0.002) | 0.002 (0.001) |
| Random Forest | 0.778 (0.007) | 0.555 (0.011) | 0.135 (0.002) | 0.000 (0.000) | 0.037 (0.002) | 0.113 (0.009) |
| RF + Platt | 0.778 (0.007) | 0.555 (0.011) | 0.135 (0.002) | 0.000 (0.000) | 0.037 (0.002) | 0.113 (0.009) |
| XGBoost | 0.782 (0.007) | 0.559 (0.012) | 0.134 (0.002) | 0.000 (0.000) | 0.038 (0.002) | 0.002 (0.001) |
| XGBoost + Platt | 0.782 (0.007) | 0.559 (0.012) | 0.134 (0.002) | 0.000 (0.000) | 0.038 (0.002) | 0.002 (0.001) |

Table R1b. B. SMOTE on fitting data: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.699 (0.007) | 0.449 (0.012) | 0.203 (0.003) | 0.051 (0.002) | 0.021 (0.002) | 0.002 (0.001) |
| LR + Platt | 0.699 (0.007) | 0.449 (0.012) | 0.154 (0.001) | 0.002 (0.001) | 0.020 (0.002) | 0.002 (0.001) |
| Random Forest | 0.762 (0.006) | 0.512 (0.011) | 0.159 (0.002) | 0.018 (0.001) | 0.031 (0.001) | 0.099 (0.012) |
| RF + Platt | 0.762 (0.006) | 0.512 (0.011) | 0.141 (0.001) | 0.001 (0.000) | 0.031 (0.001) | 0.099 (0.012) |
| XGBoost | 0.752 (0.006) | 0.504 (0.011) | 0.164 (0.002) | 0.021 (0.001) | 0.029 (0.002) | 0.002 (0.001) |
| XGBoost + Platt | 0.752 (0.006) | 0.504 (0.011) | 0.143 (0.001) | 0.001 (0.000) | 0.029 (0.002) | 0.002 (0.001) |

Table R2. Paired contrasts (mean difference across repetitions, 95% CI and p from the Nadeau-Bengio corrected resampled t-test)

| Contrast | Metric | Mean difference | 95% CI | p |
|---|---|---|---|---|
| XGBoost: SMOTE minus no SMOTE | auc | -0.0301 | [-0.0368, -0.0233] | 5.34e-10 |
| XGBoost: SMOTE minus no SMOTE | brier | +0.0296 | [+0.0273, +0.0319] | 1.08e-21 |
| RF: SMOTE minus no SMOTE | auc | -0.0158 | [-0.0205, -0.0110] | 1.87e-07 |
| LR: SMOTE minus no SMOTE | auc | -0.0234 | [-0.0292, -0.0177] | 3.62e-09 |
| XGBoost, SMOTE: Platt minus raw | brier | -0.0203 | [-0.0216, -0.0190] | 9.49e-24 |
| XGBoost, SMOTE: Platt minus raw | reliability | -0.0202 | [-0.0215, -0.0188] | 3.13e-23 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | brier | +0.0093 | [+0.0076, +0.0110] | 3.82e-12 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | resolution | -0.0088 | [-0.0105, -0.0072] | 5.91e-12 |
| XGBoost, no SMOTE: Platt minus raw | brier | +0.0000 | [-0.0001, +0.0001] | 0.887 |
| XGBoost minus RF, no SMOTE | auc | +0.0042 | [+0.0010, +0.0074] | 0.0113 |
| XGBoost minus RF, SMOTE | auc | -0.0101 | [-0.0145, -0.0056] | 7.17e-05 |
| XGBoost minus LR, no SMOTE | auc | +0.0598 | [+0.0528, +0.0669] | 7.72e-17 |
| LR: SMOTE minus no SMOTE | brier | +0.0578 | [+0.0549, +0.0606] | 2.1e-27 |
| LR: SMOTE minus no SMOTE | reliability | +0.0471 | [+0.0446, +0.0497] | 2.62e-26 |
| LR, SMOTE: Platt minus raw | brier | -0.0491 | [-0.0516, -0.0466] | 4.97e-27 |
| RF: SMOTE minus no SMOTE | brier | +0.0241 | [+0.0223, +0.0258] | 1.2e-22 |
| RF: SMOTE minus no SMOTE | reliability | +0.0176 | [+0.0166, +0.0186] | 4.73e-26 |
| RF, SMOTE: Platt minus raw | brier | -0.0176 | [-0.0185, -0.0166] | 1.57e-26 |
| XGBoost: SMOTE minus no SMOTE | reliability | +0.0205 | [+0.0191, +0.0219] | 2.29e-23 |