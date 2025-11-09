# dashboard.py
import re
import json
import pandas as pd
import plotly.express as px

# ---------- DATA HELPERS ----------
def infer_types(df: pd.DataFrame) -> pd.DataFrame:
    """Infer numeric/date types & coerce common date column names."""
    df = df.copy()
    # Make case-insensitive access easier
    lower_cols = {c.lower(): c for c in df.columns}

    # Try parse a 'date' like column if exists
    for candidate in ["date", "order_date", "created_at", "timestamp"]:
        if candidate in lower_cols:
            real = lower_cols[candidate]
            df[real] = pd.to_datetime(df[real], errors="coerce")
            break

    # Coerce numeric-looking columns
    for c in df.columns:
        if df[c].dtype == object:
            # Try numeric parse where possible
            df[c] = pd.to_numeric(df[c], errors="ignore")
    return df


# ---------- KPI COMPUTATION ----------
def _first_col_if_exists(df, names):
    for n in names:
        hit = [c for c in df.columns if c.lower() == n]
        if hit:
            return hit[0]
    return None


def compute_kpis(df: pd.DataFrame) -> dict:
    """Compute a robust set of KPIs; handles missing columns."""
    out = {
        "total_revenue": 0.0,
        "total_orders": 0.0,
        "total_visitors": 0.0,
        "conversion_rate": 0.0,
        "top_region": "—",
        "top_channel": "—",
        "top_product": "—",
    }

    # Find likely column names
    col_rev = _first_col_if_exists(df, ["revenue", "amount", "sales", "total"])
    col_ord = _first_col_if_exists(df, ["orders", "order_count", "qty"])
    col_vis = _first_col_if_exists(df, ["visitors", "sessions", "traffic"])
    col_reg = _first_col_if_exists(df, ["region", "area", "zone"])
    col_chn = _first_col_if_exists(df, ["channel", "source"])
    col_prd = _first_col_if_exists(df, ["product", "item", "sku"])

    # Totals
    if col_rev:
        out["total_revenue"] = float(pd.to_numeric(df[col_rev], errors="coerce").fillna(0).sum())
    if col_ord:
        out["total_orders"] = float(pd.to_numeric(df[col_ord], errors="coerce").fillna(0).sum())
    if col_vis:
        out["total_visitors"] = float(pd.to_numeric(df[col_vis], errors="coerce").fillna(0).sum())

    # Conversion
    if out["total_visitors"] > 0 and out["total_orders"] > 0:
        out["conversion_rate"] = out["total_orders"] / out["total_visitors"]

    # Top region/channel/product by revenue if rev exists; else by count
    metric_col = col_rev if col_rev else (col_ord if col_ord else None)

    if metric_col:
        s = pd.to_numeric(df[metric_col], errors="coerce").fillna(0)
        if col_reg: out["top_region"] = _top_by(df, col_reg, s)
        if col_chn: out["top_channel"] = _top_by(df, col_chn, s)
        if col_prd: out["top_product"] = _top_by(df, col_prd, s)
    else:
        if col_reg: out["top_region"] = df[col_reg].mode(dropna=True).iloc[0]
        if col_chn: out["top_channel"] = df[col_chn].mode(dropna=True).iloc[0]
        if col_prd: out["top_product"] = df[col_prd].mode(dropna=True).iloc[0]

    return out


def _top_by(df, by_col, values):
    grp = df.groupby(by_col, dropna=True)[values.name].sum().sort_values(ascending=False)
    return grp.index[0] if len(grp) else "—"


# ---------- PLOT FACTORY ----------
def make_plot_from_spec(df: pd.DataFrame, spec: dict):
    """
    Build a Plotly fig from an AI spec dict:
      {chart_type, x, y, reason}
    """
    chart = (spec.get("chart_type") or "").lower()
    x = spec.get("x")
    y = spec.get("y")
    reason = spec.get("reason", "")

    # Fallback to first columns if missing
    if x not in df.columns:
        x = df.columns[0]
    if y and y not in df.columns:
        y = None

    # Choose renderer
    if chart in ("bar", "column"):
        fig = px.bar(df, x=x, y=y) if y else px.bar(df, x=x)
    elif chart in ("line", "area"):
        fig = px.line(df, x=x, y=y) if y else px.line(df, x=x)
    elif chart in ("hist", "histogram"):
        numeric_col = y or x
        fig = px.histogram(df, x=numeric_col)
    elif chart in ("pie",):
        # pie: values=y, names=x if both exist; else auto
        if y:
            fig = px.pie(df, values=y, names=x)
        else:
            fig = px.pie(df, names=x)
    elif chart in ("scatter",):
        # scatter requires x & y; if missing, degrade
        if y:
            fig = px.scatter(df, x=x, y=y)
        else:
            fig = px.histogram(df, x=x)
    else:
        # Unknown type → fallback to histogram on a numeric column
        num_cols = df.select_dtypes("number").columns
        if len(num_cols):
            fig = px.histogram(df, x=num_cols[0])
        else:
            fig = px.histogram(df, x=df.columns[0])

    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig, reason
