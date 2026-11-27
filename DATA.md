# Data provenance

The experiment uses the **Default of Credit Card Clients** dataset.

- Source: UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Donor/creator: I-Cheng Yeh (donated January 2016). 30,000 credit-card holders in Taiwan; 23 predictors; target "default payment next month".
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI page.
- Citation: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- Related paper: Yeh, I.-C. and Lien, C.-h. (2009), Expert Systems with Applications, 36(2), 2473-2480.

The data file is not included in this repository. Download the `.xls` file from the UCI page and pass its path to `credit_risk_experiment.py`.
The data are cross-sectional (April-September 2005 behaviour, default in October 2005), so no out-of-time split is possible.
