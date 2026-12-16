"""Train with cross-validation and an untouched final holdout."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from src.model import build_pipeline, split_features
from src.data import download, load_data

def train(data_path=None, output_dir="artifacts"):
    frame = load_data(data_path or download())
    X, y = split_features(frame)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {}
    scores = {}
    for kind in ("logistic_regression", "random_forest"):
        models[kind] = build_pipeline(X_train, kind)
        scores[kind] = float(cross_val_score(models[kind], X_train, y_train, cv=cv, scoring="f1").mean())
    selected = max(scores, key=scores.get)
    model = models[selected].fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    metrics = dict(accuracy=accuracy_score(y_test,pred), precision=precision_score(y_test,pred,zero_division=0), recall=recall_score(y_test,pred,zero_division=0), f1=f1_score(y_test,pred,zero_division=0), roc_auc=roc_auc_score(y_test,p), average_precision=average_precision_score(y_test,p))
    defaults = {}
    categories = {}
    for col in X_train:
        s = X_train[col].dropna()
        if pd.api.types.is_numeric_dtype(s):
            defaults[col] = float(s.median())
        else:
            defaults[col] = str(s.mode().iloc[0])
            categories[col] = sorted(s.astype(str).unique().tolist())
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(pipeline=model, features=X_train.columns.tolist(), defaults=defaults, categories=categories, model_type=selected), dest/"churn_model.joblib")
    report = dict(selected_model=selected, train_rows=len(X_train), test_rows=len(X_test), class_distribution={str(k):int(v) for k,v in y.value_counts().items()}, cv_f1=scores, models={selected:{k:float(v) for k,v in metrics.items()}}, confusion_matrix=confusion_matrix(y_test,pred).tolist())
    (dest/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    parser.add_argument("--output",default="artifacts")
    args = parser.parse_args()
    print(json.dumps(train(args.data,args.output),indent=2))
