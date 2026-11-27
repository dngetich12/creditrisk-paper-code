# Data provenance

Three public datasets are used. **No data files are included in this repository**; download each from its source and pass the path to the scripts. Raw files are listed in `.gitignore`.

## 1. Default of Credit Card Clients (main dataset)
- Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Donor/creator: I-Cheng Yeh (donated January 2016). 30,000 credit-card holders in Taiwan; 23 predictors; target "default payment next month" (22.1% default).
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI page.
- Citation: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- Related paper: Yeh, I.-C. and Lien, C.-h. (2009), Expert Systems with Applications, 36(2), 2473-2480.
- Use: `python credit_risk_experiment.py <xls>` and `python repeated_pipeline.py <xls> --reps 30` (dataset `uci`, the default).
- The data are cross-sectional (April-September 2005 behaviour, default in October 2005), so no out-of-time split is possible.

## 2. Give Me Some Credit
- Source: Kaggle competition "Give Me Some Credit" (Credit Fusion and Will Cukierski, 2011), https://www.kaggle.com/competitions/GiveMeSomeCredit. File used: `cs-training.csv` (150,000 rows, 149,999 after removing one record with age below 18).
- Access: requires a Kaggle account and acceptance of the competition rules. Check the competition's rules for terms of use and redistribution; the file is not redistributed here.
- Outcome: `SeriousDlqin2yrs` (6.7% positive).
- Preparation (fixed rules, no statistics learned from the data; see `datasets.py`, `load_gmsc`): drop the row index and the record with age < 18; set missing `MonthlyIncome` and `NumberOfDependents` to 0 and add a 0/1 missing indicator for each; cap the three past-due counts at 20 (96 and 98 are codes); transform `RevolvingUtilizationOfUnsecuredLines`, `DebtRatio` and `MonthlyIncome` by log(1 + x).
- Use: `python repeated_pipeline.py cs-training.csv --dataset gmsc --reps 30`.

## 3. Statlog (German Credit Data)
- Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
- Creator: Hans Hofmann (donated 1994). 1,000 applicants; 20 attributes (13 categorical); outcome good (1) or bad (2) credit (30% bad).
- Citation: Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77
- File used: `german.data` (original categorical version). Categorical attributes are one-hot encoded (61 features). All original attributes are kept, including demographic ones; the cost matrix supplied with the dataset is not used.
- Use: `python repeated_pipeline.py german.data --dataset german --reps 100`.
- Caveat: with 200 test observations per split, estimates are noisy. SMOTE interpolates between one-hot columns here; SMOTE-NC would be more appropriate for mixed data.
