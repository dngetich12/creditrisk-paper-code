"""Builds paper Table 1, Table 2, PSI and SHAP text from results/*.csv. Both variants: SMOTE and no SMOTE."""
import pandas as pd
m = pd.read_csv("results/metrics.csv")
psi = pd.read_csv("results/psi.csv")
sh = pd.read_csv("results/shap_stability.csv")
names = {"LR":"Logistic Regression","LR+Platt":"LR + Platt","RF":"Random Forest","RF+Platt":"RF + Platt",
         "XGB":"XGBoost","XGB+Platt":"XGBoost + Platt"}
order = ["LR","LR+Platt","RF","RF+Platt","XGB","XGB+Platt"]
def ci(r,k,d=3): return f"{r[k]:.{d}f} [{r[k+'_lo']:.{d}f}, {r[k+'_hi']:.{d}f}]"
out = []
for flag, lab in ((False,"A. No resampling"),(True,"B. SMOTE on fit data")):
    s = m[m.smote==flag].set_index("model"); p = psi[psi.smote==flag].set_index("model")
    out += [f"\nTable 1{'a' if not flag else 'b'}. {lab}: discrimination and Brier score, test n=6,000 (95% bootstrap CI)\n",
            "| Model | ROC-AUC | PR-AUC | Brier | PSI |","|---|---|---|---|---|"]
    for k in order:
        r = s.loc[k]; out.append(f"| {names[k]} | {ci(r,'auc')} | {ci(r,'prauc')} | {ci(r,'brier')} | {p.loc[k,'psi_fit_vs_test']:.3f} |")
    out += [f"\nTable 2{'a' if not flag else 'b'}. {lab}: Brier decomposition (10 equal-width bins)\n",
            "| Model | Reliability | Resolution | Uncertainty | Binning term |","|---|---|---|---|---|"]
    for k in order:
        r = s.loc[k]; out.append(f"| {names[k]} | {r.reliability:.3f} | {r.resolution:.3f} | {r.uncertainty:.3f} | {r.binning_term:.4f} |")
out += ["\nSHAP stability (XGBoost, CV of mean|SHAP| over 30 bootstrap refits), top 8:\n", sh.head(8).round(3).to_string(index=False)]
open("results/paper_tables.md","w").write("\n".join(out)); print("\n".join(out))
