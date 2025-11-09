# summary.py
import os
import json
import pandas as pd
from typing import List, Tuple
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# ---------- MODEL ----------
def get_gemini_model(api_key: str | None):
    """Return a configured Gemini model object or None."""
    key = api_key or os.getenv("GOOGLE_API_KEY", "")
    if not key:
        return None
    genai.configure(api_key=key)
    return genai.GenerativeModel("models/gemini-2.5-flash")


# ---------- AI CHART SPECS ----------
def ai_chart_specs(df: pd.DataFrame, model) -> Tuple[List[dict], list]:
    """
    Ask the model for best-fit charts and return a sanitized list of spec dicts.
    Each item: {chart_type, x, y, reason}
    """
    if model is None:
        return [], []

    prompt = f"""
You are a data visualization expert.

Given a dataframe with columns:
{df.columns.tolist()}

And this small sample:
{df.head(12).to_dict()}

Pick up to 3 charts that best explain the data.
Return ONLY a JSON array. Each element must contain:
- "chart_type": one of ["bar","line","pie","histogram","scatter"]
- "x": column name to use on x-axis or category
- "y": column name for values (or null if not required)
- "reason": one sentence explaining why

Example:
[
  {{"chart_type":"bar","x":"region","y":"revenue","reason":"Compare revenue by region"}},
  {{"chart_type":"line","x":"date","y":"revenue","reason":"Trend over time"}}
]
    """.strip()

    resp = model.generate_content(prompt)
    text = (resp.text or "").strip()

    # Extract any JSON array in the response robustly
    specs = []
    try:
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            specs = json.loads(text[start:end])
    except Exception:
        specs = []

    # Basic validation
    cleaned = []
    for s in specs:
        if not isinstance(s, dict):
            continue
        cleaned.append({
            "chart_type": str(s.get("chart_type", "histogram")),
            "x": s.get("x"),
            "y": s.get("y"),
            "reason": s.get("reason", ""),
        })
    return cleaned, specs


# ---------- SUMMARY ----------
def generate_summary(df: pd.DataFrame, kpi: dict, model) -> str:
    if model is None:
        return "Add your API key to generate a summary."

    prompt = f"""
Act as a business analyst. Summarize the sales performance clearly and briefly.

Dataset preview:
{df.head(12).to_dict()}

Computed KPIs:
{kpi}

Write 4–6 bullet points:
- Key wins
- Inefficiencies or anomalies
- Channel/region/product highlight
- One actionable business recommendation
- One risk to watch

Keep it executive-ready. Avoid markdown headers; use plain bullets.
    """.strip()

    resp = model.generate_content(prompt)
    return resp.text.strip() if resp and resp.text else "No summary generated."


# ---------- Q&A ----------
def ask_analyst(df: pd.DataFrame, kpi: dict, question: str, model) -> str:
    if model is None:
        return "Add your API key to enable the chatbot."

    prompt = f"""
You answer questions using ONLY the provided data (no external info).
When you compute values, show the result and very short reasoning.

Question: "{question}"

KPIs: {kpi}

Small sample of the data:
{df.head(40).to_dict()}

If the answer cannot be derived, say what additional data is needed.
    """.strip()

    resp = model.generate_content(prompt)
    return resp.text.strip() if resp and resp.text else "No answer generated."
