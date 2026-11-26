
Table 1a. A. No resampling: discrimination and Brier score, test n=6,000 (95% bootstrap CI)

| Model | ROC-AUC | PR-AUC | Brier | PSI |
|---|---|---|---|---|
| Logistic Regression | 0.708 [0.690, 0.725] | 0.495 [0.467, 0.527] | 0.146 [0.141, 0.152] | 0.001 |
| LR + Platt | 0.708 [0.689, 0.725] | 0.495 [0.467, 0.526] | 0.147 [0.142, 0.153] | 0.001 |
| Random Forest | 0.771 [0.757, 0.785] | 0.552 [0.525, 0.582] | 0.136 [0.131, 0.141] | 0.111 |
| RF + Platt | 0.771 [0.757, 0.787] | 0.552 [0.523, 0.580] | 0.136 [0.130, 0.142] | 0.111 |
| XGBoost | 0.779 [0.764, 0.793] | 0.557 [0.528, 0.584] | 0.135 [0.129, 0.141] | 0.002 |
| XGBoost + Platt | 0.779 [0.764, 0.793] | 0.557 [0.528, 0.587] | 0.135 [0.129, 0.141] | 0.002 |

Table 2a. A. No resampling: Brier decomposition (10 equal-width bins)

| Model | Reliability | Resolution | Uncertainty | Binning term |
|---|---|---|---|---|
| Logistic Regression | 0.003 | 0.029 | 0.172 | -0.0004 |
| LR + Platt | 0.004 | 0.029 | 0.172 | -0.0003 |
| Random Forest | 0.000 | 0.036 | 0.172 | -0.0007 |
| RF + Platt | 0.000 | 0.036 | 0.172 | -0.0006 |
| XGBoost | 0.000 | 0.037 | 0.172 | -0.0006 |
| XGBoost + Platt | 0.000 | 0.037 | 0.172 | -0.0008 |

Table 1b. B. SMOTE on fit data: discrimination and Brier score, test n=6,000 (95% bootstrap CI)

| Model | ROC-AUC | PR-AUC | Brier | PSI |
|---|---|---|---|---|
| Logistic Regression | 0.694 [0.676, 0.712] | 0.455 [0.428, 0.485] | 0.204 [0.199, 0.209] | 0.001 |
| LR + Platt | 0.694 [0.677, 0.710] | 0.455 [0.425, 0.483] | 0.154 [0.148, 0.160] | 0.001 |
| Random Forest | 0.758 [0.743, 0.773] | 0.513 [0.484, 0.542] | 0.160 [0.155, 0.165] | 0.101 |
| RF + Platt | 0.758 [0.742, 0.774] | 0.513 [0.487, 0.543] | 0.142 [0.137, 0.148] | 0.101 |
| XGBoost | 0.748 [0.733, 0.763] | 0.501 [0.473, 0.533] | 0.165 [0.160, 0.170] | 0.003 |
| XGBoost + Platt | 0.748 [0.734, 0.765] | 0.501 [0.472, 0.530] | 0.144 [0.138, 0.149] | 0.003 |

Table 2b. B. SMOTE on fit data: Brier decomposition (10 equal-width bins)

| Model | Reliability | Resolution | Uncertainty | Binning term |
|---|---|---|---|---|
| Logistic Regression | 0.053 | 0.021 | 0.172 | 0.0003 |
| LR + Platt | 0.003 | 0.021 | 0.172 | -0.0000 |
| Random Forest | 0.019 | 0.031 | 0.172 | -0.0004 |
| RF + Platt | 0.000 | 0.031 | 0.172 | -0.0003 |
| XGBoost | 0.022 | 0.029 | 0.172 | 0.0000 |
| XGBoost + Platt | 0.001 | 0.029 | 0.172 | -0.0006 |

SHAP stability (XGBoost, CV of mean|SHAP| over 30 bootstrap refits), top 8:

  feature  mean_abs_shap    cv
    PAY_0          0.521 0.055
LIMIT_BAL          0.236 0.107
BILL_AMT1          0.167 0.149
 PAY_AMT2          0.129 0.181
 PAY_AMT1          0.112 0.218
    PAY_2          0.107 0.217
 PAY_AMT3          0.095 0.175
    PAY_3          0.090 0.216