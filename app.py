"""Streamlit demo. Start with streamlit run app.py."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_bundle, predict_customer

st.set_page_config(page_title="Customer Churn Risk", page_icon="📉", layout="wide")
st.title("Customer Churn Risk Explorer")
st.caption("Portfolio demonstration — predictions are model estimates, not guarantees.")

@st.cache_resource
def model():
    return load_bundle()

try:
    bundle = model()
except FileNotFoundError:
    st.error("Model not found. Run python -m src.train first.")
    st.stop()

st.sidebar.header("Customer details")
input_values = {}
for name, default in bundle["defaults"].items():
    if isinstance(default, (int, float)):
        input_values[name] = st.sidebar.number_input(name.replace("_", " "), value=float(default))
    else:
        options = bundle.get("categories", {}).get(name)
        input_values[name] = st.sidebar.selectbox(name.replace("_", " "), options, index=options.index(default)) if options else st.sidebar.text_input(name.replace("_", " "), value=str(default))

if st.sidebar.button("Predict churn risk", type="primary"):
    result = predict_customer(input_values, bundle)
    col1, col2 = st.columns(2)
    col1.metric("Churn probability", f"{result['churn_probability']:.1%}")
    col2.metric("Risk band", result["risk"])
    st.progress(result["churn_probability"])
    st.info("Risk bands: Low <40%, Medium 40–69%, High >=70%. These are demo thresholds, not calibrated business rules.")

st.subheader("Model information")
st.write(f"Selected algorithm: **{bundle['model_type'].replace('_', ' ').title()}**")
metrics = Path("artifacts/metrics.json")
if metrics.exists():
    st.dataframe(pd.DataFrame(__import__("json").loads(metrics.read_text())["models"]).T)
