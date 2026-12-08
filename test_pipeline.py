import pandas as pd
import pytest
from src.pipeline import build_model

def test_model_pipeline_fits_and_scores():
    df = pd.DataFrame({
        "tenure_months":[2,8,18,30,42,54,5,25,36,48,12,60],
        "monthly_fee":[80,70,60,55,45,40,95,65,50,35,75,30],
        "support_tickets_90d":[3,2,1,0,0,0,4,1,0,0,2,0],
        "late_payments_6m":[2,1,0,0,0,0,3,1,0,0,1,0],
        "contract_type":["monthly","monthly","annual","annual","two_year","two_year"]*2,
        "payment_method":["card","wallet","card","bank_transfer"]*3,
        "promo_customer":[1,1,0,0,0,0]*2
    })
    y = pd.Series([1,1,0,0,0,0,1,1,0,0,1,0])
    model = build_model()
    model.fit(df, y)
    scores = model.predict_proba(df)[:,1]
    assert len(scores) == len(df)
    assert ((scores >= 0) & (scores <= 1)).all()

def test_customer_ids_are_unique_in_sample():
    df = pd.read_csv("data/customers.csv")
    assert df.customer_id.notna().all()
    assert not df.customer_id.duplicated().any()
