# app.py
import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv

# Local modules
from dashboard import (
    infer_types,
    compute_kpis,
    make_plot_from_spec,
)
from summary import (
    get_gemini_model,
    ai_chart_specs,
    generate_summary,
    ask_analyst,
)

# ---------- ENV / SETUP ----------
load_dotenv()
st.set_page_config(page_title="Custom Dashboard Generator Agent", layout="wide")

# Sidebar: API Key (env + override box)
with st.sidebar:
    st.header("🔐 API")
    default_key = os.getenv("GOOGLE_API_KEY", "")
    api_key = st.text_input(
        "Google API Key (Gemini)", 
        type="password", 
        value=default_key, 
        help="Loaded from .env as GOOGLE_API_KEY; you can override here."
    )
    st.caption("Model: **Gemini 2.5 Flash**")

# Build a Gemini model instance (or None if empty key)
model = get_gemini_model(api_key)

st.title("Custom Dashboard Generator Agent")
st.caption("Upload a CSV → Auto KPIs, AI Visuals, Summary, and a Chatbot")

# ---------- FILE UPLOAD ----------
uploaded = st.file_uploader("Upload CSV", type=["csv"])
if not uploaded:
    st.info("Drop a **sales.csv** (or any business CSV) to start.")
    st.stop()

# ---------- LOAD DATA ----------
try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read file: {e}")
    st.stop()

# Try to infer types & parse dates
df = infer_types(df)

# ---------- PREVIEW ----------
st.subheader("Data Preview")
st.dataframe(df.head(20), use_container_width=True)

# ---------- KPIs ----------
st.subheader("Key Metrics")
kpi = compute_kpis(df)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Revenue", f"{kpi['total_revenue']:,.0f}")
col2.metric("Total Orders", f"{kpi['total_orders']:,.0f}")
col3.metric("Total Visitors", f"{kpi['total_visitors']:,.0f}")
col4.metric("Conversion Rate", f"{kpi['conversion_rate']:.2%}")

col5, col6, col7 = st.columns(3)
col5.metric("Top Region", kpi["top_region"])
col6.metric("Top Channel", kpi["top_channel"])
col7.metric("Top Product", kpi["top_product"])

# ---------- AI VISUALIZATIONS ----------
st.subheader("AI-Recommended Visualizations")

if not model:
    st.warning("No API key detected. Visual recommendations require Gemini.")
else:
    specs, raw = ai_chart_specs(df, model)
    if not specs:
        st.warning("Model could not produce specs. Falling back to a default chart.")
        fig = px.histogram(df, x=df.select_dtypes("number").columns[0]) if len(df.select_dtypes("number").columns) else px.histogram(df, x=df.columns[0])
        st.plotly_chart(fig, use_container_width=True)
    else:
        for i, spec in enumerate(specs, start=1):
            fig, caption = make_plot_from_spec(df, spec)
            with st.container():
                st.plotly_chart(fig, use_container_width=True)
                if caption:
                    st.caption(f"**Why this chart?** {caption}")
        with st.expander("See AI spec JSON"):
            st.code(json.dumps(raw, indent=2), language="json")

# ---------- SUMMARY ----------
st.subheader("Narrative Summary")
if not model:
    st.info("Add your API key to generate a business summary.")
else:
    st.write(generate_summary(df, kpi, model))

# ---------- CHATBOT ----------
st.subheader("Ask Your Data Anything")
user_q = st.text_input("Question")
if user_q and model:
    st.info(ask_analyst(df, kpi, user_q, model))

# ---------- FOOTER ----------
st.caption("Built with Streamlit · Plotly · pandas · Gemini 2.5 Flash")
