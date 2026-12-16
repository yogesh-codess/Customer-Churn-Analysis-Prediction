# Customer Churn Analysis & Prediction

**End-to-end churn ML portfolio project** by Yogesh Andhare. Original EDA/RFM notebook is retained alongside a reproducible Python training pipeline, Streamlit app, FastAPI service, tests and CI.

> **Dataset required:** The original notebook loads `ecommerce_customer_churn_dataset.csv`, but this CSV is not committed to GitHub. Put your authorized copy in `data/ecommerce_customer_churn_dataset.csv` before training. Historical notebook results (91.6% accuracy, 76% churn recall, 93% precision, 84% F1) **have not been reproduced or validated with the upgraded pipeline**.

## Project files

| Path | What it does |
|---|---|
| `CUSTOMER_CHURN_ANALYSIS.ipynb` | Preserved original EDA, RFM analysis and original experiments |
| `src/model.py` | Input schema, missing-value handling, categorical encoding and classifiers |
| `src/train.py` | Train/test split, model comparison, evaluation and model saving |
| `src/predict.py` | Shared prediction helper |
| `app.py` | Interactive Streamlit prediction form |
| `api/main.py` | REST API with `/health`, `/features`, `/predict`, and `/docs` |
| `tests/test_model.py` | Basic automated tests using synthetic sample data |
| `artifacts/` | Generated model and metrics (not committed) |

## Run locally

Install Python 3.11 and execute from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Place ecommerce_customer_churn_dataset.csv inside data/
.venv\Scripts\python.exe -m src.train --data data/ecommerce_customer_churn_dataset.csv
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m streamlit run app.py
```

The training command creates `artifacts/churn_model.joblib` and `artifacts/metrics.json`. To run the separate API:

```powershell
.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Open http://localhost:8000/docs for interactive API documentation. Example request to `POST /predict`:

```json
{"features": {"Age": 43, "Login_Frequency": 14}}
```

`GET /features` exposes all feature names and default values. Fields not supplied use training-derived median/mode defaults. Do not load untrusted joblib artifacts.

## Model design

- Splits before preprocessing to avoid train/test leakage from imputation or categorical encoding.
- Pipelines: median numeric imputation, standardization, most-frequent categorical imputation, one-hot encoding with unknown-category handling.
- Compares class-weighted Logistic Regression and Random Forest.
- Reports held-out accuracy, precision, recall, F1, ROC-AUC and average precision, plus class counts.
- Selects by held-out F1 with recall as tie-breaker. **Important:** for publishable performance assessment, replace this preliminary selection with cross-validation/validation-set tuning and evaluate just once on a separate untouched test set.

This is an educational application, **not** a deployed production service. Probability bands (Low <40%, Medium <70%, High otherwise) are illustrative and uncalibrated. The underlying dataset, feature provenance and previous performance claims still need independent verification. No claim is made that predictions cause retention improvements.

## Docker (after local training)

```bash
docker build -t customer-churn-api .
docker run -p 8000:8000 customer-churn-api
```

## Next improvements

Add cross-validated hyperparameter tuning, a final holdout, SHAP or permutation explanations, model calibration, batch scoring, better input validation, model monitoring and deployment security.

**Author:** [Yogesh Andhare](https://github.com/yogesh-codess)
