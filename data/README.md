# Local input data

Put the original `ecommerce_customer_churn_dataset.csv` here. The original notebook references this filename, but the dataset is **not committed** to the repository. Do not upload confidential customer data.

The training pipeline expects a `Churned` label containing 0 or 1 and numerical/categorical feature columns. The original analysis used approximately 50,000 rows and 25 columns including the label. Train with `python -m src.train --data data/ecommerce_customer_churn_dataset.csv`.
