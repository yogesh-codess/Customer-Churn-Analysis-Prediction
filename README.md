# Customer Churn Analysis & Prediction

End-to-end telecom churn classification portfolio project by Yogesh Andhare.

Uses the [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d), with 7,043 customer records. The original e-commerce notebook is retained as historical work; its unavailable dataset and historical metrics are not part of this experiment.

## Quick start

Python 3.11 recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

Training automatically downloads the IBM sample if missing, cleans TotalCharges, removes customer identifiers, and encodes Churn. Five-fold stratified cross-validation selects Logistic Regression or Random Forest by F1 using training data only. The selected model is evaluated on an untouched 20% test split. Results and confusion matrix are written to artifacts/metrics.json.

## Verified holdout results

Measured on 16 December 2026 in [master CI run #5](https://github.com/yogesh-codess/Customer-Churn-Analysis-Prediction/actions/runs/49839188306), Python 3.11.18. Training: 5,634 rows; holdout: 1,409 rows. Logistic Regression selected by training-only CV F1 (0.6279 vs Random Forest 0.6257).

| Metric | Holdout value |
|---|---:|
| Accuracy | 0.7381 |
| Precision | 0.5043 |
| Recall | 0.7834 |
| F1 | 0.6136 |
| ROC-AUC | 0.8413 |
| Average precision | 0.6326 |

Confusion matrix (actual rows, predicted columns; non-churn then churn): `[[747, 288], [81, 293]]`. Six tests passed with one dependency deprecation warning. Docker and live deployment were not verified. [Metrics artifact](https://github.com/yogesh-codess/Customer-Churn-Analysis-Prediction/actions/runs/49839188306/artifacts/17019368515).

## API and tests

```bash
python -m pip install httpx
python -m pytest -q
uvicorn api.main:app --reload
```

Open http://localhost:8000/docs. Use GET /features to discover inputs and POST /predict to score customers. Example: {"features":{"tenure":12,"MonthlyCharges":70}}.

## Structure

- src/data.py: dataset acquisition and cleaning
- src/model.py: preprocessing and classifiers
- src/train.py: cross-validation, evaluation and artifact generation
- src/predict.py: inference
- app.py: Streamlit UI
- api/main.py: FastAPI service
- tests/: unit and end-to-end tests
- CUSTOMER_CHURN_ANALYSIS.ipynb: historical e-commerce analysis

GitHub Actions downloads data, trains models, runs API and Streamlit smoke tests, and publishes the metrics JSON as a workflow artifact. Risk bands are illustrative; model scores are not calibrated probabilities or evidence of intervention effectiveness. This is a sample-data educational project, not a deployed production service.
