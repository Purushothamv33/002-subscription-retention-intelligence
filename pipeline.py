"""Train a reproducible churn model and export customer risk outputs."""
from pathlib import Path
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customers.csv"
OUT = ROOT / "outputs"

def build_model():
    numeric = ["tenure_months", "monthly_fee", "support_tickets_90d",
               "late_payments_6m", "promo_customer"]
    categorical = ["contract_type", "payment_method"]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000,
                                                                   class_weight="balanced",
                                                                   random_state=42))])

def run():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    required = {"customer_id","tenure_months","monthly_fee","support_tickets_90d",
                "late_payments_6m","contract_type","payment_method","promo_customer","churned"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.customer_id.isna().any() or df.customer_id.duplicated().any():
        raise ValueError("customer_id must be present and unique")
    if not set(df.churned.dropna().unique()).issubset({0,1}):
        raise ValueError("churned must be binary")
    features = df.drop(columns=["customer_id","churned"])
    target = df["churned"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=.25, random_state=42, stratify=target)
    model = build_model()
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(features)[:,1]
    test_prob = model.predict_proba(x_test)[:,1]
    test_pred = (test_prob >= .5).astype(int)
    metrics = {
        "rows": int(len(df)),
        "churn_rate": round(float(target.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 4),
        "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist()
    }
    scored = df[["customer_id","tenure_months","monthly_fee","contract_type",
                 "support_tickets_90d","late_payments_6m","churned"]].copy()
    scored["churn_probability"] = probabilities.round(4)
    scored["risk_band"] = pd.cut(probabilities, bins=[-0.001,.30,.60,1.001],
                                 labels=["Low","Medium","High"])
    scored["monthly_revenue_at_risk"] = (scored.monthly_fee * probabilities).round(2)
    scored.sort_values("churn_probability", ascending=False).to_csv(OUT/"customer_risk.csv", index=False)
    summary = scored.groupby("risk_band", observed=False).agg(
        customers=("customer_id","count"),
        average_probability=("churn_probability","mean"),
        monthly_revenue_at_risk=("monthly_revenue_at_risk","sum")
    ).reset_index()
    summary.to_csv(OUT/"segment_summary.csv", index=False)
    (OUT/"model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics

if __name__ == "__main__":
    run()
