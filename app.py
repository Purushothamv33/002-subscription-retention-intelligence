from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
st.set_page_config(page_title="Retention Intelligence", page_icon="📈", layout="wide")
st.title("Subscription Retention Intelligence")
st.caption("Customer churn risk • recurring revenue exposure • prioritised retention")
risk_path, metrics_path = OUT/"customer_risk.csv", OUT/"model_metrics.json"
if not risk_path.exists() or not metrics_path.exists():
    st.warning("Run `python -m src.pipeline` first to generate the model outputs.")
    st.stop()
df = pd.read_csv(risk_path)
metrics = json.loads(metrics_path.read_text())
revenue = df.monthly_revenue_at_risk.sum()
high = df[df.risk_band=="High"]
c1,c2,c3,c4 = st.columns(4)
c1.metric("Customers scored", f"{len(df):,}")
c2.metric("Observed churn rate", f"{metrics['churn_rate']:.1%}")
c3.metric("High-risk customers", f"{len(high):,}")
c4.metric("Expected monthly revenue at risk", f"${revenue:,.0f}")
st.divider()
left,right = st.columns(2)
with left:
    st.subheader("Risk distribution")
    counts = df.risk_band.value_counts().rename_axis("Risk").reset_index(name="Customers")
    st.plotly_chart(px.pie(counts, names="Risk", values="Customers", hole=.55), use_container_width=True)
with right:
    st.subheader("Revenue exposure by contract")
    seg = df.groupby("contract_type", as_index=False).monthly_revenue_at_risk.sum()
    st.plotly_chart(px.bar(seg, x="contract_type", y="monthly_revenue_at_risk",
                           labels={"monthly_revenue_at_risk":"Expected monthly revenue at risk",
                                   "contract_type":"Contract"}), use_container_width=True)
st.subheader("Prioritised retention queue")
min_risk = st.slider("Minimum churn probability", 0.0, 1.0, 0.60, 0.05)
filtered = df[df.churn_probability >= min_risk].sort_values("monthly_revenue_at_risk", ascending=False)
st.dataframe(filtered, use_container_width=True, hide_index=True)
st.download_button("Download prioritised queue", filtered.to_csv(index=False),
                   file_name="retention_queue.csv", mime="text/csv")
with st.expander("Model evaluation"):
    st.json(metrics)
st.info("Synthetic demonstration data only. Validate on representative historical data before operational use.")
