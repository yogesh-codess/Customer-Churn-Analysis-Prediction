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
