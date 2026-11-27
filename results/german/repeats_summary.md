Repeated-pipeline results: 100 repetitions of the full pipeline (stratified random 80/20 splits, seeds 1000-1099).


Table R1a. A. No resampling: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.776 (0.032) | 0.596 (0.048) | 0.172 (0.014) | 0.014 (0.006) | 0.051 (0.011) | 0.059 (0.027) |
| LR + Platt | 0.776 (0.032) | 0.596 (0.048) | 0.169 (0.011) | 0.009 (0.005) | 0.049 (0.010) | 0.059 (0.027) |
| Random Forest | 0.789 (0.032) | 0.621 (0.053) | 0.168 (0.007) | 0.008 (0.004) | 0.049 (0.010) | 0.150 (0.064) |
| RF + Platt | 0.789 (0.032) | 0.621 (0.053) | 0.165 (0.011) | 0.009 (0.004) | 0.052 (0.011) | 0.150 (0.064) |
| XGBoost | 0.784 (0.032) | 0.624 (0.053) | 0.169 (0.015) | 0.013 (0.006) | 0.053 (0.011) | 0.239 (0.085) |
| XGBoost + Platt | 0.784 (0.032) | 0.624 (0.053) | 0.165 (0.011) | 0.008 (0.004) | 0.052 (0.011) | 0.239 (0.085) |

Table R1b. B. SMOTE on fitting data: mean (SD) across repetitions

| Model | ROC-AUC | PR-AUC | Brier | Reliability | Resolution | PSI |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.759 (0.034) | 0.559 (0.048) | 0.199 (0.017) | 0.035 (0.009) | 0.045 (0.010) | 0.061 (0.027) |
| LR + Platt | 0.759 (0.034) | 0.559 (0.048) | 0.176 (0.010) | 0.010 (0.006) | 0.044 (0.010) | 0.061 (0.027) |
| Random Forest | 0.782 (0.031) | 0.597 (0.057) | 0.170 (0.009) | 0.010 (0.004) | 0.048 (0.011) | 0.150 (0.065) |
| RF + Platt | 0.782 (0.031) | 0.597 (0.057) | 0.168 (0.011) | 0.010 (0.006) | 0.051 (0.011) | 0.150 (0.065) |
| XGBoost | 0.783 (0.032) | 0.622 (0.053) | 0.170 (0.016) | 0.014 (0.007) | 0.053 (0.012) | 0.229 (0.087) |
| XGBoost + Platt | 0.783 (0.032) | 0.622 (0.053) | 0.166 (0.011) | 0.008 (0.004) | 0.052 (0.011) | 0.229 (0.087) |

Table R2. Paired contrasts (mean difference across repetitions, 95% CI and p from the Nadeau-Bengio corrected resampled t-test)

| Contrast | Metric | Mean difference | 95% CI | p |
|---|---|---|---|---|
| XGBoost: SMOTE minus no SMOTE | auc | -0.0013 | [-0.0119, +0.0093] | 0.805 |
| XGBoost: SMOTE minus no SMOTE | brier | +0.0011 | [-0.0043, +0.0066] | 0.678 |
| RF: SMOTE minus no SMOTE | auc | -0.0071 | [-0.0177, +0.0035] | 0.187 |
| LR: SMOTE minus no SMOTE | auc | -0.0170 | [-0.0339, -0.0000] | 0.0497 |
| XGBoost, SMOTE: Platt minus raw | brier | -0.0042 | [-0.0101, +0.0017] | 0.164 |
| XGBoost, SMOTE: Platt minus raw | reliability | -0.0054 | [-0.0125, +0.0018] | 0.14 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | brier | -0.0030 | [-0.0099, +0.0038] | 0.379 |
| XGBoost: (SMOTE + Platt) minus (no SMOTE, raw) | resolution | -0.0014 | [-0.0084, +0.0057] | 0.704 |
| XGBoost, no SMOTE: Platt minus raw | brier | -0.0033 | [-0.0089, +0.0022] | 0.233 |
| XGBoost minus RF, no SMOTE | auc | -0.0050 | [-0.0269, +0.0169] | 0.652 |
| XGBoost minus RF, SMOTE | auc | +0.0008 | [-0.0200, +0.0216] | 0.939 |
| XGBoost minus LR, no SMOTE | auc | +0.0081 | [-0.0144, +0.0306] | 0.476 |
| LR: SMOTE minus no SMOTE | brier | +0.0274 | [+0.0166, +0.0382] | 2.13e-06 |
| LR: SMOTE minus no SMOTE | reliability | +0.0210 | [+0.0115, +0.0305] | 3e-05 |
| LR, SMOTE: Platt minus raw | brier | -0.0233 | [-0.0335, -0.0130] | 1.84e-05 |
| RF: SMOTE minus no SMOTE | brier | +0.0020 | [-0.0016, +0.0056] | 0.272 |
| RF: SMOTE minus no SMOTE | reliability | +0.0011 | [-0.0036, +0.0059] | 0.634 |
| RF, SMOTE: Platt minus raw | brier | -0.0021 | [-0.0061, +0.0020] | 0.313 |
| XGBoost: SMOTE minus no SMOTE | reliability | +0.0008 | [-0.0055, +0.0070] | 0.807 |