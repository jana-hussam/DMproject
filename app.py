"""
Retail Analytics Dashboard - Customer Behavior & Market Basket Analysis
Data Mining Project

Run with:  streamlit run app.py
"""
import inspect
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from plotly.subplots import make_subplots
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

st.set_page_config(page_title="Retail Analytics Dashboard", page_icon="🛍️",
                   layout="wide", initial_sidebar_state="expanded")

# ======================================================================
# Constants
# ======================================================================
DEFAULT_PATH = Path(__file__).parent / "data" / "purchase_data.csv"
REQUIRED_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity",
                    "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
NON_PRODUCTS = ["POST", "D", "M", "BANK CHARGES", "DOT", "CRUK",
                "PADS", "AMAZONFEE", "S", "B"]

PAGES = ["🏠 Overview", "👥 Customer Segments", "🚨 Outlier Radar",
         "🛒 Market Basket", "⚖️ Model Comparison"]
OUTLIER_METHODS = ["Z-Score", "IQR", "Standard Deviation"]
CLUSTER_METHODS = ["K-Means", "Hierarchical"]

COLORS = ["#7C5CFF", "#22D3EE", "#F472B6", "#FBBF24", "#34D399",
          "#FB7185", "#60A5FA", "#A78BFA"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
COUNTRY_FIX = {"Eire": "Ireland", "Usa": "United States",
               "Rsa": "South Africa", "Czech Republic": "Czechia"}

# width argument differs between Streamlit versions
PLOT_KW = ({"width": "stretch"}
           if "width" in inspect.signature(st.plotly_chart).parameters
           else {"use_container_width": True})
DF_KW = ({"width": "stretch"}
         if "width" in inspect.signature(st.dataframe).parameters
         else {"use_container_width": True})
_CHART_COUNTER = [0]  # resets on every script run


# ======================================================================
# Look & feel
# ======================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp {
  color: #E6E9F5;
  background:
    radial-gradient(1100px 600px at 8% -10%, #1d2155 0%, transparent 60%),
    radial-gradient(900px 500px at 100% 0%, #3b1352 0%, transparent 55%),
    #0B1020;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1450px; }
h1, h2, h3, h4, p, label, span, div { color: inherit; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #151b3a 0%, #0c1024 100%);
  border-right: 1px solid rgba(255,255,255,.07);
}
.brand { display:flex; align-items:center; gap:12px; padding: 6px 4px 14px; }
.brand .logo { font-size: 30px; background: linear-gradient(135deg,#7C5CFF,#22D3EE);
  width:46px; height:46px; border-radius:14px; display:flex; align-items:center;
  justify-content:center; box-shadow: 0 8px 24px rgba(124,92,255,.45); }
.brand .name { font-weight:700; font-size:17px; line-height:1.15; }
.brand .tag { font-size:11px; opacity:.6; }
.side-title { font-size:11px; letter-spacing:.14em; text-transform:uppercase;
  opacity:.55; margin: 16px 0 6px; font-weight:600; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
  background: rgba(255,255,255,.04); padding: 9px 14px; border-radius: 12px;
  margin-bottom: 6px; border: 1px solid transparent; transition: all .2s ease; width:100%;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background: rgba(124,92,255,.18); transform: translateX(4px);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(90deg, rgba(124,92,255,.5), rgba(34,211,238,.22));
  border-color: rgba(124,92,255,.65); box-shadow: 0 6px 18px rgba(124,92,255,.25);
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child:not([data-testid="stMarkdownContainer"]) { display:none; }

/* ---------- hero ---------- */
.hero {
  border-radius: 22px; padding: 26px 32px; margin-bottom: 18px; position: relative; overflow: hidden;
  background: linear-gradient(120deg, #4c2fd6, #7C5CFF, #22D3EE, #7C5CFF, #4c2fd6);
  background-size: 300% 300%; animation: gradientShift 14s ease infinite;
  box-shadow: 0 18px 50px rgba(76,47,214,.35);
}
.hero h1 { margin:0; font-size: 31px; font-weight:700; color:#fff; letter-spacing:-.3px; }
.hero p { margin: 6px 0 0; color: rgba(255,255,255,.85); font-size: 14.5px; }
.hero .pills { margin-top: 14px; display:flex; flex-wrap:wrap; gap:8px; }
.hero .pill { background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
  padding: 4px 12px; border-radius: 999px; font-size: 12px; backdrop-filter: blur(6px); color:#fff; }
.hero:after { content:""; position:absolute; right:-60px; top:-60px; width:220px; height:220px;
  border-radius:50%; background: rgba(255,255,255,.10); animation: floaty 7s ease-in-out infinite; }
@keyframes gradientShift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@keyframes floaty { 0%,100%{transform:translateY(0)} 50%{transform:translateY(18px)} }
@keyframes fadeUp { from{opacity:0; transform:translateY(16px)} to{opacity:1; transform:none} }

/* ---------- KPI cards ---------- */
.kpi-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(185px,1fr)); gap:14px; margin: 4px 0 20px; }
.kpi {
  background: linear-gradient(145deg, rgba(255,255,255,.075), rgba(255,255,255,.02));
  border: 1px solid rgba(255,255,255,.09); border-radius: 18px; padding: 16px 18px;
  animation: fadeUp .6s ease both; transition: transform .25s ease, box-shadow .25s ease, border-color .25s;
  position: relative; overflow:hidden;
}
.kpi:before { content:""; position:absolute; inset:0 0 auto 0; height:3px;
  background: linear-gradient(90deg,#7C5CFF,#22D3EE,#F472B6); }
.kpi:hover { transform: translateY(-6px) scale(1.02); border-color: rgba(124,92,255,.6);
  box-shadow: 0 16px 36px rgba(124,92,255,.3); }
.kpi-icon { font-size: 22px; }
.kpi-label { font-size: 12px; opacity:.65; text-transform: uppercase; letter-spacing:.08em; margin-top:4px; }
.kpi-value { font-size: 27px; font-weight:700; margin-top:2px;
  background: linear-gradient(90deg,#fff,#c9c2ff); -webkit-background-clip:text; background-clip:text; color: transparent; }
.kpi-sub { font-size: 11.5px; opacity:.55; margin-top:2px; }

/* ---------- section headings & cards ---------- */
.section { margin: 10px 0 8px; animation: fadeUp .5s ease both; }
.section h3 { margin:0; font-size: 20px; font-weight:600; }
.section h3:after { content:""; display:block; width:54px; height:3px; margin-top:6px; border-radius:3px;
  background: linear-gradient(90deg,#7C5CFF,#22D3EE); }
.section p { margin:6px 0 0; font-size:13px; opacity:.62; }
div[data-testid="stPlotlyChart"] {
  background: rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07);
  border-radius: 18px; padding: 8px; animation: fadeUp .55s ease both;
  transition: border-color .25s, box-shadow .25s;
}
div[data-testid="stPlotlyChart"]:hover { border-color: rgba(124,92,255,.45); box-shadow: 0 10px 30px rgba(0,0,0,.35); }
.empty { text-align:center; padding: 44px 20px; border: 1.5px dashed rgba(255,255,255,.18);
  border-radius: 22px; background: rgba(255,255,255,.025); animation: fadeUp .6s ease both; }
.empty .big { font-size: 46px; animation: floaty 4s ease-in-out infinite; display:inline-block; }
.empty h4 { margin: 8px 0 4px; font-size: 19px; }
.empty p { opacity:.6; margin:0; font-size:13.5px; }
.note { border-left: 3px solid #22D3EE; background: rgba(34,211,238,.08); padding: 9px 14px;
  border-radius: 0 12px 12px 0; font-size: 13px; margin: 8px 0; }

/* ---------- widgets ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(255,255,255,.04); padding: 5px; border-radius: 14px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 6px 14px; height: auto; transition: background .2s; }
.stTabs [data-baseweb="tab"]:hover { background: rgba(124,92,255,.18); }
.stTabs [aria-selected="true"] { background: linear-gradient(90deg,#7C5CFF,#5b8cff) !important; color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; border: none; font-weight: 600; color: #fff; transition: transform .2s, box-shadow .2s;
  background: linear-gradient(90deg,#7C5CFF,#22D3EE);
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-3px); box-shadow: 0 10px 24px rgba(124,92,255,.45); color:#fff; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,.08); }
footer { visibility: hidden; }
.foot { text-align:center; opacity:.4; font-size:12px; margin-top: 30px; }
</style>
"""


def style_fig(fig, height=420, title=None):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins, sans-serif", color="#E6E9F5"),
        colorway=COLORS,
        margin=dict(l=20, r=20, t=64 if title else 30, b=20),
        title=dict(text=title, x=0.02, font=dict(size=17)) if title else None,
        hoverlabel=dict(bgcolor="#1b2142", font_size=13),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)",
                     zerolinecolor="rgba(255,255,255,.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)",
                     zerolinecolor="rgba(255,255,255,.12)")
    return fig


def show(fig, height=420, title=None):
    style_fig(fig, height, title)
    _CHART_COUNTER[0] += 1
    st.plotly_chart(fig, key=f"chart_{_CHART_COUNTER[0]}", **PLOT_KW)


def table(df, **kwargs):
    st.dataframe(df, hide_index=True, **DF_KW, **kwargs)


def kpi_row(items):
    cards = ""
    for i, (icon, label, value, sub) in enumerate(items):
        cards += (f'<div class="kpi" style="animation-delay:{i * 0.07:.2f}s">'
                  f'<div class="kpi-icon">{icon}</div>'
                  f'<div class="kpi-label">{label}</div>'
                  f'<div class="kpi-value">{value}</div>'
                  f'<div class="kpi-sub">{sub}</div></div>')
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="section"><h3>{title}</h3><p>{sub}</p></div>',
                unsafe_allow_html=True)


def empty_state(icon, title, text):
    st.markdown(f'<div class="empty"><div class="big">{icon}</div>'
                f'<h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def money(x):
    if abs(x) >= 1e6:
        return f"£{x / 1e6:.2f}M"
    if abs(x) >= 1e3:
        return f"£{x / 1e3:.1f}K"
    return f"£{x:,.0f}"


# ======================================================================
# Data loading and cleaning
# ======================================================================
def _read_csv_bytes(raw_bytes):
    for enc in ("utf-8", "ISO-8859-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc,
                               on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read the file. Please upload a valid CSV.")


def clean_transactions(raw):
    """Same cleaning steps used in the notebook (Part 2)."""
    df = raw.copy()
    df.columns = [str(c).replace("ï»¿", "").replace("\ufeff", "").strip()
                  for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df = df[REQUIRED_COLUMNS].copy()
    for col in ["Quantity", "UnitPrice", "CustomerID"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceNo", "StockCode", "Description",
                           "Quantity", "UnitPrice", "InvoiceDate"])
    for col in ["InvoiceNo", "StockCode", "Description", "Country"]:
        df[col] = df[col].astype(str).str.strip()
    df["Description"] = df["Description"].str.upper()
    df["Country"] = df["Country"].str.upper()
    df = df.drop_duplicates()
    df = df[~df["InvoiceNo"].str.startswith("C")
            & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
    if df.empty:
        raise ValueError("No valid purchase rows left after cleaning.")
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Loading and cleaning the default dataset...")
def load_default():
    return clean_transactions(_read_csv_bytes(DEFAULT_PATH.read_bytes()))


@st.cache_data(show_spinner="Loading and cleaning your file...")
def load_upload(raw_bytes):
    return clean_transactions(_read_csv_bytes(raw_bytes))


@st.cache_data(show_spinner=False)
def compute_rfm(_df, key):
    d = _df.dropna(subset=["CustomerID"])
    if d.empty:
        raise ValueError("The data has no valid CustomerID values.")
    ref_date = d["InvoiceDate"].max() + pd.Timedelta(days=1)
    g = d.groupby("CustomerID")
    rfm = pd.DataFrame({
        "Recency": (ref_date - g["InvoiceDate"].max()).dt.days,
        "Frequency": g["InvoiceNo"].nunique(),
        "Monetary": g["TotalAmount"].sum(),
    }).reset_index()
    rfm["CustomerID"] = rfm["CustomerID"].astype(int)
    return rfm[rfm["Monetary"] > 0].reset_index(drop=True)


@st.cache_data(show_spinner="Crunching the numbers...")
def overview_data(_df, key):
    d = _df
    inv = (d.groupby("InvoiceNo")
           .agg(Date=("InvoiceDate", "min"), Revenue=("TotalAmount", "sum"),
                Units=("Quantity", "sum"), Items=("StockCode", "nunique"),
                Country=("Country", "first"),
                CustomerID=("CustomerID", "first")).reset_index())
    inv["Month"] = inv["Date"].dt.to_period("M").dt.to_timestamp()
    inv["Weekday"] = inv["Date"].dt.dayofweek
    inv["Hour"] = inv["Date"].dt.hour

    monthly = (inv.groupby("Month")
               .agg(Revenue=("Revenue", "sum"), Orders=("InvoiceNo", "count"))
               .reset_index())
    monthly["AOV"] = monthly["Revenue"] / monthly["Orders"]

    heat = (inv.groupby(["Weekday", "Hour"]).size().unstack(fill_value=0)
            .reindex(index=range(7), fill_value=0))

    prod = (d.groupby("Description")
            .agg(Quantity=("Quantity", "sum"), Revenue=("TotalAmount", "sum"),
                 AvgPrice=("UnitPrice", "mean"),
                 Orders=("InvoiceNo", "nunique")).reset_index())
    country = (d.groupby("Country")
               .agg(Revenue=("TotalAmount", "sum"),
                    Orders=("InvoiceNo", "nunique"),
                    Customers=("CustomerID", "nunique"))
               .reset_index().sort_values("Revenue", ascending=False))
    cp = d.groupby(["Country", "Description"])["TotalAmount"].sum().reset_index()
    country_month = (inv.groupby(["Month", "Country"])["Revenue"].sum()
                     .reset_index())
    lines = d[["Quantity", "UnitPrice", "TotalAmount"]].sample(
        min(len(d), 30000), random_state=42)
    return dict(inv=inv, monthly=monthly, heat=heat, prod=prod,
                country=country, cp=cp, country_month=country_month,
                lines=lines)


# ======================================================================
# Analysis functions
# ======================================================================
def outlier_flags(x, method, threshold):
    """Return (flag, score, lower, upper, score_label) for one method."""
    x = x.astype(float)
    mean, std = x.mean(), x.std()
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    if method in ("Z-Score", "Standard Deviation"):
        score = ((x - mean) / std).abs()
        lower, upper = mean - threshold * std, mean + threshold * std
        label = "Absolute Z-Score"
    else:
        score = np.maximum((q1 - x) / iqr, (x - q3) / iqr)
        lower, upper = q1 - threshold * iqr, q3 + threshold * iqr
        label = "Distance beyond quartiles (IQR units)"
    return score > threshold, score, lower, upper, label


def run_outliers(rfm, method, feature, threshold):
    flag, score, lower, upper, label = outlier_flags(
        rfm[feature], method, threshold)
    res = rfm.copy()
    res["Score"] = score
    res["Outlier"] = flag.astype(int)
    res["Status"] = np.where(flag, "Outlier", "Normal")

    # all three methods on the same feature, default thresholds
    compare = pd.DataFrame({
        "Method": ["Z-Score (k=3)", "Standard Deviation (k=2)", "IQR (1.5x)"],
        "Outliers": [int(outlier_flags(rfm[feature], "Z-Score", 3)[0].sum()),
                     int(outlier_flags(rfm[feature],
                                       "Standard Deviation", 2)[0].sum()),
                     int(outlier_flags(rfm[feature], "IQR", 1.5)[0].sum())]})
    compare["Share (%)"] = (compare["Outliers"] / len(rfm) * 100).round(2)
    return dict(method=method, feature=feature, threshold=threshold, res=res,
                lower=lower, upper=upper, label=label, compare=compare)


def _prepare_features(rfm, scaling, log_monetary):
    X = rfm[["Recency", "Frequency", "Monetary"]].astype(float).copy()
    if log_monetary:
        X["Monetary"] = np.log1p(X["Monetary"])
    if scaling == "StandardScaler":
        return StandardScaler().fit_transform(X)
    if scaling == "MinMaxScaler":
        return MinMaxScaler().fit_transform(X)
    return X.values


def _sse(X, labels):
    total = 0.0
    for c in np.unique(labels):
        pts = X[labels == c]
        total += float(((pts - pts.mean(axis=0)) ** 2).sum())
    return total


def _silhouette(X, labels):
    sample = 5000 if len(X) > 5000 else None
    return silhouette_score(X, labels, sample_size=sample, random_state=42)


def name_segments(data):
    """Suggest a business label for each cluster from its RFM profile."""
    prof = data.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    std = prof.std(ddof=0).replace(0, 1)
    z = (prof - prof.mean()) / std
    score = z["Frequency"] + z["Monetary"] - z["Recency"]
    order = score.sort_values(ascending=False).index.tolist()
    pool = ["Champions", "Loyal Customers", "Potential Loyalists",
            "Needs Attention", "At Risk", "Lost / Inactive"]
    idx = np.round(np.linspace(0, len(pool) - 1, len(order))).astype(int)
    return {c: f"C{c} · {pool[i]}" for c, i in zip(order, idx)}


def run_clustering(rfm, method, k, scaling, log_monetary, link):
    notes = []
    data = rfm.copy()
    if method == "Hierarchical" and len(data) > 8000:
        data = data.sample(8000, random_state=42).reset_index(drop=True)
        notes.append("Hierarchical clustering is memory-heavy, so a random "
                     "sample of 8,000 customers was used.")
    X = _prepare_features(data, scaling, log_monetary)

    if method == "K-Means":
        labels = KMeans(n_clusters=k, random_state=42,
                        n_init=10).fit_predict(X)
    else:
        labels = AgglomerativeClustering(n_clusters=k,
                                         linkage=link).fit_predict(X)
    data["Cluster"] = labels
    names = name_segments(data)
    data["Segment"] = data["Cluster"].map(names)
    data["LogFrequency"] = np.log10(data["Frequency"])
    data["LogMonetary"] = np.log10(data["Monetary"])

    out = dict(method=method, k=k, data=data, names=names, notes=notes,
               sse=_sse(X, labels), sil=_silhouette(X, labels),
               dbi=davies_bouldin_score(X, labels), link=link)

    if method == "K-Means":
        ks = list(range(2, 11))
        sses, sils = [], []
        for kk in ks:
            m = KMeans(n_clusters=kk, random_state=42, n_init=10).fit(X)
            sses.append(m.inertia_)
            sils.append(_silhouette(X, m.labels_))
        out["selection"] = (ks, sses, sils)
    else:
        Xd = X
        if len(Xd) > 3000:
            idx = np.random.RandomState(42).choice(len(Xd), 3000,
                                                   replace=False)
            Xd = Xd[idx]
            notes.append("The dendrogram uses a random sample of 3,000 "
                         "customers.")
        dd = dendrogram(linkage(Xd, method=link), truncate_mode="lastp",
                        p=30, no_plot=True)
        out["dendro"] = (dd["icoord"], dd["dcoord"])
    return out


def run_apriori(df, country, top_n, min_support, min_conf, min_lift,
                max_len):
    d = df[~df["StockCode"].isin(NON_PRODUCTS)]
    if country != "ALL":
        d = d[d["Country"] == country]
    if d.empty:
        raise ValueError("No transactions for the selected country.")

    top_items = (d.groupby("Description")["InvoiceNo"].nunique()
                 .nlargest(top_n).index)
    d = d[d["Description"].isin(top_items)]
    basket = (d.groupby(["InvoiceNo", "Description"])["Quantity"].sum()
              .unstack(fill_value=0) > 0)
    n_tx = len(basket)
    # drop products that can never be frequent (saves memory and time)
    basket = basket.loc[:, basket.mean() >= min_support]

    out = dict(n_tx=n_tx, n_products=basket.shape[1], itemsets=None,
               rules=None, msg=None)
    if basket.shape[1] < 2:
        out["msg"] = ("Fewer than 2 products reach the min support. Lower "
                      "min_support or raise Top N products.")
        return out

    itemsets = apriori(basket, min_support=min_support, use_colnames=True,
                       max_len=max_len, low_memory=True)
    out["itemsets"] = itemsets
    if itemsets.empty:
        out["msg"] = "No frequent itemsets found. Lower min_support."
        return out

    try:
        rules = association_rules(itemsets, metric="confidence",
                                  min_threshold=min_conf)
    except TypeError:  # newer mlxtend versions need num_itemsets
        rules = association_rules(itemsets, num_itemsets=n_tx,
                                  metric="confidence", min_threshold=min_conf)
    rules = rules[rules["lift"] >= min_lift]
    if rules.empty:
        out["msg"] = ("No rules satisfy the thresholds. Lower min_confidence,"
                      " min_lift or min_support.")
        return out

    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
    rules["Antecedents"] = rules["antecedents"].apply(
        lambda s: ", ".join(sorted(s)))
    rules["Consequents"] = rules["consequents"].apply(
        lambda s: ", ".join(sorted(s)))
    out["rules"] = rules[["Antecedents", "Consequents", "support",
                          "confidence", "lift"]].round(4)
    return out


def run_comparison(rfm, k):
    # 1. outlier methods on Monetary
    outl = pd.DataFrame({
        "Method": ["Z-Score (k=3)", "Standard Deviation (k=2)", "IQR (1.5x)"],
        "Outliers": [int(outlier_flags(rfm["Monetary"], "Z-Score", 3)[0].sum()),
                     int(outlier_flags(rfm["Monetary"],
                                       "Standard Deviation", 2)[0].sum()),
                     int(outlier_flags(rfm["Monetary"], "IQR", 1.5)[0].sum())]})
    outl["Share (%)"] = (outl["Outliers"] / len(rfm) * 100).round(2)

    # 2. K-Means vs Hierarchical on the same standardized features
    X = _prepare_features(rfm, "StandardScaler", True)
    rows = []
    Xh, n_note = X, None
    if len(X) > 8000:
        idx = np.random.RandomState(42).choice(len(X), 8000, replace=False)
        Xh, n_note = X[idx], "Hierarchical used a sample of 8,000 customers."
    for name, Xm, model in [
            ("K-Means", X, KMeans(n_clusters=k, random_state=42, n_init=10)),
            ("Hierarchical", Xh,
             AgglomerativeClustering(n_clusters=k, linkage="ward"))]:
        lab = model.fit_predict(Xm)
        rows.append({"Method": name, "SSE": _sse(Xm, lab),
                     "Silhouette": _silhouette(Xm, lab),
                     "Davies-Bouldin": davies_bouldin_score(Xm, lab)})
    clus = pd.DataFrame(rows)

    # 3. effect of scaling on K-Means
    rows = []
    for name in ["None", "StandardScaler", "MinMaxScaler"]:
        Xs = _prepare_features(rfm, name, False)
        lab = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
        rows.append({"Scaling": "Unscaled" if name == "None" else name,
                     "SSE": _sse(Xs, lab), "Silhouette": _silhouette(Xs, lab)})
    scal = pd.DataFrame(rows)
    return dict(k=k, outliers=outl, clustering=clus, scaling=scal, note=n_note)


# ======================================================================
# Overview page
# ======================================================================
def page_overview(df, rfm, ov):
    inv, monthly = ov["inv"], ov["monthly"]
    kpi_row([
        ("💰", "Revenue", money(df["TotalAmount"].sum()), "all valid purchases"),
        ("🧾", "Orders", f"{len(inv):,}", "unique invoices"),
        ("👥", "Customers", f"{len(rfm):,}", "with a CustomerID"),
        ("📦", "Products", f"{df['Description'].nunique():,}", "distinct items"),
        ("🛍️", "Avg order value", money(inv["Revenue"].mean()), "per invoice"),
        ("🌍", "Countries", f"{df['Country'].nunique():,}",
         f"{df['InvoiceDate'].min():%b %Y} → {df['InvoiceDate'].max():%b %Y}"),
    ])

    tabs = st.tabs(["📈 Sales Trends", "📦 Products", "🌍 Geography",
                    "👥 Customers", "📊 Distributions"])

    # ---- Sales trends -------------------------------------------------
    with tabs[0]:
        section("Revenue over time",
                "Monthly revenue with a 3-month rolling mean and control "
                "limits (mean ± 3 standard deviations).")
        mean, sd = monthly["Revenue"].mean(), monthly["Revenue"].std()
        roll = monthly["Revenue"].rolling(3, min_periods=1).mean()
        ucl, lcl = mean + 3 * sd, max(0, mean - 3 * sd)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["Revenue"],
                                 mode="lines+markers", name="Monthly revenue",
                                 fill="tozeroy", line=dict(color="#7C5CFF", width=3),
                                 fillcolor="rgba(124,92,255,.22)"))
        fig.add_trace(go.Scatter(x=monthly["Month"], y=roll, mode="lines",
                                 name="3-month rolling mean",
                                 line=dict(color="#22D3EE", width=3, dash="dot")))
        fig.add_hline(y=ucl, line_dash="dash", line_color="#F472B6",
                      annotation_text="Upper control limit")
        fig.add_hline(y=lcl, line_dash="dash", line_color="#FBBF24",
                      annotation_text="Lower control limit")
        show(fig, 430)
        note("The last month in the data is usually incomplete, so its drop "
             "is expected.")

        c1, c2 = st.columns(2)
        with c1:
            section("Orders and average order value")
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=monthly["Month"], y=monthly["Orders"],
                                 name="Orders", marker_color="#7C5CFF",
                                 opacity=.85), secondary_y=False)
            fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["AOV"],
                                     name="Avg order value", mode="lines+markers",
                                     line=dict(color="#FBBF24", width=3)),
                          secondary_y=True)
            show(fig, 390)
        with c2:
            section("When do customers buy?",
                    "Number of orders by weekday and hour.")
            heat = ov["heat"]
            fig = go.Figure(go.Heatmap(
                z=heat.values, x=[f"{h}:00" for h in heat.columns],
                y=WEEKDAYS, colorscale="Plasma",
                hovertemplate="%{y} %{x}<br>%{z} orders<extra></extra>"))
            show(fig, 390)

    # ---- Products -----------------------------------------------------
    with tabs[1]:
        c1, c2 = st.columns([3, 2])
        with c1:
            section("Top 10 products")
            metric = st.radio("Rank by", ["Quantity", "Revenue"],
                              horizontal=True, key="prod_metric")
            top = (ov["prod"].nlargest(10, metric).iloc[::-1])
            fig = go.Figure(go.Bar(
                x=top[metric], y=top["Description"], orientation="h",
                marker=dict(color=top[metric], colorscale="Viridis"),
                hovertemplate="%{y}<br>%{x:,.0f}<extra></extra>"))
            show(fig, 440)
        with c2:
            section("Basket size",
                    "Distinct products per order.")
            cap = inv["Items"].quantile(0.99)
            fig = px.histogram(inv[inv["Items"] <= cap], x="Items", nbins=40,
                               color_discrete_sequence=["#22D3EE"])
            fig.update_layout(xaxis_title="Products per order",
                              yaxis_title="Orders", bargap=0.05)
            show(fig, 440)

        section("Price vs volume",
                "Top 60 products by revenue. Bubble size = revenue.")
        top60 = ov["prod"].nlargest(60, "Revenue")
        fig = px.scatter(top60, x="AvgPrice", y="Quantity", size="Revenue",
                         color="Orders", hover_name="Description",
                         log_x=True, log_y=True, size_max=46,
                         color_continuous_scale="Turbo")
        fig.update_layout(xaxis_title="Average unit price (£)",
                          yaxis_title="Units sold")
        show(fig, 470)

    # ---- Geography ----------------------------------------------------
    with tabs[2]:
        country = ov["country"].copy()
        country["Name"] = country["Country"].str.title().replace(COUNTRY_FIX)
        country["LogRevenue"] = np.log10(country["Revenue"].clip(lower=1))

        section("Revenue map", "Colour uses a log scale so smaller markets "
                "stay visible.")
        fig = px.choropleth(country, locations="Name",
                            locationmode="country names", color="LogRevenue",
                            hover_name="Name",
                            hover_data={"Revenue": ":,.0f", "LogRevenue": False},
                            color_continuous_scale="Viridis")
        fig.update_geos(bgcolor="rgba(0,0,0,0)", showframe=False,
                        showcoastlines=False, landcolor="#1a2040",
                        showland=True, projection_type="natural earth")
        fig.update_coloraxes(showscale=False)
        show(fig, 470)

        excl = st.checkbox("Exclude United Kingdom from the charts below",
                           value=True, key="excl_uk")
        sub = country[country["Name"] != "United Kingdom"] if excl else country

        c1, c2 = st.columns(2)
        with c1:
            section("Top 10 countries by revenue")
            top = sub.head(10).iloc[::-1]
            fig = go.Figure(go.Bar(
                x=top["Revenue"], y=top["Name"], orientation="h",
                marker=dict(color=top["Revenue"], colorscale="Sunset"),
                hovertemplate="%{y}<br>£%{x:,.0f}<extra></extra>"))
            show(fig, 420)
        with c2:
            section("Market share", "Top 5 countries plus all others.")
            top5 = country.head(5)[["Name", "Revenue"]]
            other = pd.DataFrame({"Name": ["Other countries"],
                                  "Revenue": [country["Revenue"].iloc[5:].sum()]})
            pie = pd.concat([top5, other])
            fig = px.pie(pie, names="Name", values="Revenue", hole=0.55)
            fig.update_traces(textinfo="percent+label",
                              marker=dict(line=dict(color="#0B1020", width=2)))
            show(fig, 420)

        section("What each market buys",
                "Treemap of the top markets and their best-selling products "
                "by revenue.")
        keep = sub.head(8)["Country"].tolist()
        tm = ov["cp"][ov["cp"]["Country"].isin(keep)].copy()
        tm = (tm.sort_values("TotalAmount", ascending=False)
              .groupby("Country").head(6))
        tm["Country"] = tm["Country"].str.title()
        fig = px.treemap(tm, path=["Country", "Description"],
                         values="TotalAmount", color="Country")
        fig.update_traces(marker=dict(line=dict(color="#0B1020", width=2)))
        show(fig, 480)

        section("Monthly revenue race ▶",
                "Press play to watch the top non-UK markets month by month.")
        cm = ov["country_month"]
        top8 = (ov["country"][ov["country"]["Country"] != "UNITED KINGDOM"]
                .head(8)["Country"].tolist())
        pv = (cm[cm["Country"].isin(top8)]
              .pivot(index="Month", columns="Country", values="Revenue")
              .reindex(columns=top8).fillna(0))
        long = pv.reset_index().melt(id_vars="Month", var_name="Country",
                                     value_name="Revenue")
        long["Frame"] = long["Month"].dt.strftime("%b %Y")
        long["Country"] = long["Country"].str.title()
        fig = px.bar(long, x="Country", y="Revenue", color="Country",
                     animation_frame="Frame",
                     range_y=[0, max(long["Revenue"].max() * 1.1, 1)])
        fig.update_layout(showlegend=False)
        show(fig, 460)

    # ---- Customers ----------------------------------------------------
    with tabs[3]:
        m = np.sort(rfm["Monetary"].values)
        cum = np.cumsum(m) / m.sum()
        x = np.arange(1, len(m) + 1) / len(m)
        top20 = 1 - cum[max(int(0.8 * len(m)) - 1, 0)]
        c1, c2 = st.columns([3, 2])
        with c1:
            section("Revenue concentration",
                    "Lorenz curve: how much of the revenue comes from the "
                    "best customers.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=cum, fill="tozeroy",
                                     name="Cumulative revenue",
                                     line=dict(color="#7C5CFF", width=3),
                                     fillcolor="rgba(124,92,255,.25)"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect equality",
                                     line=dict(color="#94a3b8", dash="dash")))
            fig.update_layout(xaxis_title="Share of customers (poorest → best)",
                              yaxis_title="Share of revenue",
                              xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            show(fig, 400)
        with c2:
            section("Spearman correlation of RFM")
            corr = rfm[["Recency", "Frequency", "Monetary"]].corr(
                method="spearman")
            fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                            color_continuous_scale="RdBu_r")
            fig.update_coloraxes(showscale=False)
            show(fig, 400)
            kpi_row([("🏆", "Top 20% customers",
                      f"{top20 * 100:.0f}%", "of total revenue")])

        section("RFM distributions", "Frequency and Monetary are shown on a "
                "log10 scale because they are very skewed.")
        fig = make_subplots(rows=1, cols=3, subplot_titles=(
            "Recency (days)", "Frequency (log10)", "Monetary (log10)"))
        for i, (vals, col) in enumerate([
                (rfm["Recency"], COLORS[0]),
                (np.log10(rfm["Frequency"]), COLORS[1]),
                (np.log10(rfm["Monetary"]), COLORS[2])], start=1):
            fig.add_trace(go.Histogram(x=vals, nbinsx=40, marker_color=col,
                                       showlegend=False), row=1, col=i)
        show(fig, 340)

    # ---- Distributions ------------------------------------------------
    with tabs[4]:
        c1, c2 = st.columns(2)
        vals = inv["Revenue"]
        with c1:
            section("Order value distribution",
                    "Clipped at the 99th percentile for readability.")
            fig = px.histogram(vals[vals <= vals.quantile(0.99)], nbins=60,
                               marginal="box",
                               color_discrete_sequence=["#7C5CFF"])
            fig.update_layout(xaxis_title="Order value (£)", showlegend=False)
            show(fig, 430)
        with c2:
            section("Q-Q plot",
                    "Points far from the line mean the data is not normal.")
            scale = st.radio("Scale", ["Raw", "Log10"], horizontal=True,
                             key="qq_scale")
            sample = vals.sample(min(len(vals), 5000), random_state=42)
            sample = np.log10(sample.clip(lower=0.01)) if scale == "Log10" \
                else sample
            (osm, osr), (slope, intercept, _) = stats.probplot(sample,
                                                               dist="norm")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers",
                                     name="Order value",
                                     marker=dict(color="#22D3EE", size=5,
                                                 opacity=.7)))
            fig.add_trace(go.Scatter(x=osm, y=slope * np.asarray(osm) + intercept,
                                     mode="lines", name="Normal line",
                                     line=dict(color="#F472B6", dash="dash")))
            fig.update_layout(xaxis_title="Theoretical quantiles",
                              yaxis_title="Sample quantiles")
            show(fig, 400)

        section("Box plots of the raw columns",
                "Log scale. Dots are potential outliers.")
        lines = ov["lines"]
        fig = make_subplots(rows=1, cols=3, subplot_titles=(
            "Quantity", "Unit price (£)", "Line total (£)"))
        for i, (col, color) in enumerate([("Quantity", COLORS[0]),
                                          ("UnitPrice", COLORS[1]),
                                          ("TotalAmount", COLORS[2])], start=1):
            fig.add_trace(go.Box(y=lines[col], marker_color=color,
                                 boxpoints="outliers", showlegend=False),
                          row=1, col=i)
            fig.update_yaxes(type="log", row=1, col=i)
        show(fig, 420)


# ======================================================================
# Customer segments page
# ======================================================================
def render_segments(res):
    data, k = res["data"], res["k"]
    names = res["names"]
    ordered = [names[c] for c in sorted(names)]
    cmap = {n: COLORS[i % len(COLORS)] for i, n in enumerate(ordered)}

    kpi_row([
        ("👥", "Customers", f"{len(data):,}", res["method"]),
        ("🧩", "Clusters", str(k), "segments found"),
        ("📉", "SSE", f"{res['sse']:,.1f}", "lower = tighter clusters"),
        ("🎯", "Silhouette", f"{res['sil']:.3f}", "higher is better"),
        ("📐", "Davies-Bouldin", f"{res['dbi']:.3f}", "lower is better"),
    ])
    for n in res["notes"]:
        note(n)

    tabs = st.tabs(["🌌 3D View", "🔵 2D Bubble", "🕸️ Profiles", "🍩 Sizes",
                    "📉 Model Selection", "📋 Data"])
    with tabs[0]:
        fig = px.scatter_3d(
            data, x="Recency", y="LogFrequency", z="LogMonetary",
            color="Segment", color_discrete_map=cmap,
            category_orders={"Segment": ordered}, opacity=.78,
            hover_data={"CustomerID": True, "Frequency": True,
                        "Monetary": ":,.0f", "LogFrequency": False,
                        "LogMonetary": False})
        fig.update_traces(marker=dict(size=3))
        fig.update_layout(scene=dict(
            xaxis_title="Recency (days)", yaxis_title="log10 Frequency",
            zaxis_title="log10 Monetary",
            xaxis=dict(backgroundcolor="rgba(0,0,0,0)"),
            yaxis=dict(backgroundcolor="rgba(0,0,0,0)"),
            zaxis=dict(backgroundcolor="rgba(0,0,0,0)")))
        show(fig, 600, "Customer segments in RFM space (drag to rotate)")
    with tabs[1]:
        fig = px.scatter(data, x="Recency", y="Monetary", size="Frequency",
                         color="Segment", color_discrete_map=cmap,
                         category_orders={"Segment": ordered}, log_y=True,
                         size_max=30, opacity=.65,
                         hover_data=["CustomerID", "Frequency"])
        show(fig, 520, "Recency vs Monetary (bubble size = Frequency)")
    with tabs[2]:
        prof = (data.groupby("Segment")
                .agg(Customers=("CustomerID", "count"),
                     Avg_Recency=("Recency", "mean"),
                     Avg_Frequency=("Frequency", "mean"),
                     Avg_Monetary=("Monetary", "mean"),
                     Revenue=("Monetary", "sum")).reindex(ordered))
        prof["Revenue_Share_%"] = prof["Revenue"] / prof["Revenue"].sum() * 100
        cols = ["Avg_Recency", "Avg_Frequency", "Avg_Monetary"]
        c1, c2 = st.columns(2)
        with c1:
            norm = prof[cols] / prof[cols].max()
            theta = ["Recency", "Frequency", "Monetary"]
            fig = go.Figure()
            for seg in ordered:
                v = norm.loc[seg].tolist()
                fig.add_trace(go.Scatterpolar(
                    r=v + v[:1], theta=theta + theta[:1], name=seg,
                    fill="toself", opacity=.55,
                    line=dict(color=cmap[seg], width=2)))
            fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                         radialaxis=dict(range=[0, 1.05])))
            show(fig, 440, "Segment radar (each axis scaled to its max)")
            note("Recency counts days since the last purchase, so a "
                 "<b>lower</b> value is better.")
        with c2:
            z = (prof[cols] - prof[cols].mean()) / prof[cols].std(
                ddof=0).replace(0, 1)
            fig = go.Figure(go.Heatmap(
                z=z.values, x=theta, y=ordered, colorscale="RdBu_r",
                zmid=0, text=np.round(z.values, 2), texttemplate="%{text}",
                hovertemplate="%{y} · %{x}<br>z-score %{z:.2f}<extra></extra>"))
            show(fig, 440, "How each segment differs from the average (z-score)")
        out = prof.drop(columns="Revenue").round(2).reset_index()
        table(out)
    with tabs[3]:
        sizes = data["Segment"].value_counts().reindex(ordered)
        rev = data.groupby("Segment")["Monetary"].sum().reindex(ordered)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Pie(labels=sizes.index, values=sizes.values,
                                   hole=.58, sort=False,
                                   marker=dict(colors=[cmap[s] for s in sizes.index],
                                               line=dict(color="#0B1020", width=2))))
            show(fig, 420, "Customers per segment")
        with c2:
            fig = go.Figure(go.Bar(x=rev.index, y=rev.values,
                                   marker_color=[cmap[s] for s in rev.index],
                                   hovertemplate="%{x}<br>£%{y:,.0f}<extra></extra>"))
            fig.update_layout(yaxis_title="Revenue (£)")
            show(fig, 420, "Revenue per segment")
    with tabs[4]:
        if res["method"] == "K-Means":
            ks, sses, sils = res["selection"]
            fig = make_subplots(rows=1, cols=2, subplot_titles=(
                "Elbow method (SSE)", "Silhouette score"))
            fig.add_trace(go.Scatter(x=ks, y=sses, mode="lines+markers",
                                     line=dict(color=COLORS[0], width=3),
                                     showlegend=False), row=1, col=1)
            fig.add_trace(go.Scatter(x=ks, y=sils, mode="lines+markers",
                                     line=dict(color=COLORS[4], width=3),
                                     showlegend=False), row=1, col=2)
            for c in (1, 2):
                fig.add_vline(x=k, line_dash="dash", line_color="#F472B6",
                              row=1, col=c)
                fig.update_xaxes(title_text="k", row=1, col=c)
            show(fig, 420)
            note(f"The dashed line marks your choice, k = {k}. Look for the "
                 "bend in the elbow and the highest silhouette.")
        else:
            ic, dc = res["dendro"]
            fig = go.Figure()
            for xs, ys in zip(ic, dc):
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                         line=dict(color="#22D3EE", width=1.6),
                                         hoverinfo="skip", showlegend=False))
            fig.update_layout(xaxis=dict(showticklabels=False),
                              yaxis_title="Merge distance")
            show(fig, 440, f"Dendrogram ({res['link']} linkage, last 30 merges)")
    with tabs[5]:
        table(data[["CustomerID", "Recency", "Frequency", "Monetary",
                    "Cluster", "Segment"]].round(2))
        st.download_button(
            "⬇️ Download clusters (CSV)",
            data[["CustomerID", "Recency", "Frequency", "Monetary", "Cluster",
                  "Segment"]].to_csv(index=False).encode(),
            file_name="customer_segments.csv", mime="text/csv")


# ======================================================================
# Outlier page
# ======================================================================
def render_outliers(res):
    d, feat = res["res"], res["feature"]
    n_out = int(d["Outlier"].sum())
    kpi_row([
        ("👥", "Customers", f"{len(d):,}", feat),
        ("🚨", "Outliers", f"{n_out:,}", res["method"]),
        ("📊", "Share", f"{n_out / len(d) * 100:.2f}%", "of all customers"),
        ("⬇️", "Lower bound", f"{res['lower']:,.1f}", "below = outlier"),
        ("⬆️", "Upper bound", f"{res['upper']:,.1f}", "above = outlier"),
    ])
    if res["method"] in ("Z-Score", "Standard Deviation"):
        note("Z-Score and Standard Deviation are the same rule (mean ± k × std) "
             "written in different units, so with the same k they flag the "
             "same customers.")
    cmap = {"Normal": "#22D3EE", "Outlier": "#F472B6"}
    tabs = st.tabs(["📊 Score Plot", "🔵 Scatter", "📦 Box Plot",
                    "⚔️ Methods Compared", "📋 Outliers"])
    with tabs[0]:
        fig = px.histogram(d, x="Score", color="Status", nbins=60, log_y=True,
                           color_discrete_map=cmap, barmode="overlay",
                           opacity=.85)
        fig.add_vline(x=res["threshold"], line_dash="dash",
                      line_color="#FBBF24", line_width=3,
                      annotation_text=f"threshold = {res['threshold']}")
        fig.update_layout(xaxis_title=res["label"],
                          yaxis_title="Customers (log scale)")
        show(fig, 460, "Anomaly score distribution")
    with tabs[1]:
        fig = px.scatter(d, x="Frequency", y="Monetary", color="Status",
                         color_discrete_map=cmap, log_x=True, log_y=True,
                         opacity=.7, hover_data=["CustomerID", "Recency"])
        show(fig, 480, "Frequency vs Monetary: normal vs outlier customers")
    with tabs[2]:
        fig = go.Figure(go.Box(y=d[feat], name=feat, boxpoints="all",
                               jitter=.4, pointpos=-1.6,
                               marker=dict(color="#7C5CFF", size=4, opacity=.5),
                               line=dict(color="#22D3EE")))
        fig.add_hline(y=res["upper"], line_dash="dash", line_color="#F472B6",
                      annotation_text="upper bound")
        if res["lower"] > d[feat].min():
            fig.add_hline(y=res["lower"], line_dash="dash",
                          line_color="#FBBF24", annotation_text="lower bound")
        fig.update_yaxes(type="log" if feat != "Recency" else "linear")
        show(fig, 480, f"Distribution of {feat} with the detection bounds")
    with tabs[3]:
        comp = res["compare"]
        fig = go.Figure(go.Bar(x=comp["Method"], y=comp["Outliers"],
                               marker_color=COLORS[:3], text=comp["Outliers"],
                               textposition="outside"))
        fig.update_layout(yaxis_title="Detected customers")
        show(fig, 420, f"Outliers found in {feat} (default thresholds)")
        table(comp)
    with tabs[4]:
        out = (d[d["Outlier"] == 1].sort_values("Score", ascending=False)
               [["CustomerID", "Recency", "Frequency", "Monetary", "Score"]]
               .round(2))
        table(out)
        st.download_button("⬇️ Download all customers with flags (CSV)",
                           d.drop(columns="Status").to_csv(index=False).encode(),
                           file_name="outlier_results.csv", mime="text/csv")


# ======================================================================
# Market basket page
# ======================================================================
def rules_network(rules, n=12):
    top = rules.head(n)
    nodes = list(dict.fromkeys(list(top["Antecedents"])
                               + list(top["Consequents"])))
    ang = {nd: 2 * np.pi * i / len(nodes) for i, nd in enumerate(nodes)}
    pos = {nd: (np.cos(a), np.sin(a)) for nd, a in ang.items()}
    fig = go.Figure()
    lmax = top["lift"].max()
    for _, r in top.iterrows():
        x0, y0 = pos[r["Antecedents"]]
        x1, y1 = pos[r["Consequents"]]
        fig.add_annotation(
            x=x1 * .93, y=y1 * .93, ax=x0 * .93, ay=y0 * .93, xref="x",
            yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3,
            arrowsize=1.1, arrowwidth=1 + 3 * r["lift"] / lmax,
            arrowcolor="rgba(124,92,255,.65)")
    fig.add_trace(go.Scatter(
        x=[pos[nd][0] for nd in nodes], y=[pos[nd][1] for nd in nodes],
        mode="markers+text", text=[nd[:26] for nd in nodes],
        textposition=["top center" if pos[nd][1] >= 0 else "bottom center"
                      for nd in nodes],
        hovertext=nodes, hoverinfo="text",
        marker=dict(size=20, color=COLORS[1],
                    line=dict(color="#0B1020", width=2))))
    fig.update_layout(showlegend=False,
                      xaxis=dict(visible=False, range=[-1.6, 1.6]),
                      yaxis=dict(visible=False, range=[-1.5, 1.5]))
    return fig


def render_basket(res):
    kpi = [("🧾", "Transactions", f"{res['n_tx']:,}", "invoices analysed"),
           ("📦", "Products used", f"{res['n_products']:,}", "above min support")]
    if res["itemsets"] is not None:
        kpi.append(("🧩", "Frequent itemsets", f"{len(res['itemsets']):,}",
                    "Apriori output"))
    if res["rules"] is not None:
        r = res["rules"]
        kpi += [("🔗", "Rules", f"{len(r):,}", "after filters"),
                ("📏", "Avg support", f"{r['support'].mean():.3f}", ""),
                ("✅", "Avg confidence", f"{r['confidence'].mean():.3f}", ""),
                ("🚀", "Avg lift", f"{r['lift'].mean():.2f}", ">1 = positive link")]
    kpi_row(kpi)
    if res["msg"]:
        note(res["msg"])
        return

    rules, itemsets = res["rules"], res["itemsets"]
    tabs = st.tabs(["📋 Rules", "🏆 Top Rules", "🫧 Support vs Confidence",
                    "🕸️ Rule Network", "🧺 Frequent Itemsets"])
    with tabs[0]:
        sort_by = st.selectbox("Sort by", ["lift", "confidence", "support"],
                               key="rules_sort")
        view = rules.sort_values(sort_by, ascending=False)
        table(view, column_config={
            "support": st.column_config.ProgressColumn(
                "support", min_value=0, max_value=float(rules["support"].max()),
                format="%.3f"),
            "confidence": st.column_config.ProgressColumn(
                "confidence", min_value=0, max_value=1, format="%.2f"),
            "lift": st.column_config.NumberColumn("lift", format="%.2f"),
        })
        st.download_button("⬇️ Download rules (CSV)",
                           view.to_csv(index=False).encode(),
                           file_name="association_rules.csv", mime="text/csv")
    with tabs[1]:
        metric = st.radio("Rank rules by", ["lift", "confidence", "support"],
                          horizontal=True, key="top_metric")
        n = st.slider("Rules to show", 5, 20, 10, key="top_n_rules")
        top = rules.sort_values(metric, ascending=False).head(n).iloc[::-1]
        labels = [f"{a} → {c}"[:80] for a, c in
                  zip(top["Antecedents"], top["Consequents"])]
        fig = go.Figure(go.Bar(
            x=top[metric], y=labels, orientation="h",
            marker=dict(color=top["lift"], colorscale="Viridis",
                        colorbar=dict(title="Lift")),
            hovertemplate="%{y}<br>" + metric + " = %{x:.3f}<extra></extra>"))
        show(fig, max(420, 40 * n + 120), f"Top {n} rules by {metric}")
    with tabs[2]:
        fig = px.scatter(rules, x="support", y="confidence", color="lift",
                         size="lift", size_max=28,
                         color_continuous_scale="Turbo",
                         hover_data=["Antecedents", "Consequents"])
        show(fig, 500, "Each bubble is a rule (size and colour = lift)")
    with tabs[3]:
        fig = rules_network(rules)
        show(fig, 560, "Top 12 rules as a network (arrow = antecedent → "
                       "consequent, thicker = higher lift)")
    with tabs[4]:
        f = itemsets.copy()
        f["Itemset"] = f["itemsets"].apply(lambda s: ", ".join(sorted(s)))
        f["Size"] = f["itemsets"].apply(len)
        top = f.sort_values("support", ascending=False).head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=top["support"],
                               y=[t[:80] for t in top["Itemset"]],
                               orientation="h",
                               marker=dict(color=top["support"],
                                           colorscale="Sunset")))
        show(fig, 480, "Most frequent itemsets")
        counts = f["Size"].value_counts().sort_index()
        fig = go.Figure(go.Bar(x=[f"{i} item(s)" for i in counts.index],
                               y=counts.values, marker_color=COLORS[2],
                               text=counts.values, textposition="outside"))
        show(fig, 340, "Frequent itemsets by size")


# ======================================================================
# Model comparison page
# ======================================================================
def render_comparison(res):
    k = res["k"]
    kpi_row([("🧩", "Clusters (k)", str(k), "used for all models"),
             ("🚨", "Outlier methods", "3", "Z-Score, SD, IQR"),
             ("🧠", "Clustering methods", "2", "K-Means, Hierarchical")])
    if res["note"]:
        note(res["note"])

    section("Outlier methods", "Customers flagged on Monetary.")
    o = res["outliers"]
    fig = go.Figure(go.Bar(x=o["Method"], y=o["Outliers"],
                           marker_color=COLORS[:3], text=o["Outliers"],
                           textposition="outside"))
    fig.update_layout(yaxis_title="Detected customers")
    show(fig, 380)

    section("Clustering methods",
            "Same features, same k. Lower SSE and Davies-Bouldin and higher "
            "Silhouette are better.")
    c = res["clustering"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "SSE", "Silhouette", "Davies-Bouldin"))
    for i, col in enumerate(["SSE", "Silhouette", "Davies-Bouldin"], start=1):
        fig.add_trace(go.Bar(x=c["Method"], y=c[col], marker_color=COLORS[:2],
                             text=c[col].round(3), textposition="outside",
                             showlegend=False), row=1, col=i)
    show(fig, 400)
    table(c.round(4))

    section("Effect of scaling on K-Means",
            "Unscaled vs StandardScaler vs MinMaxScaler.")
    s = res["scaling"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Silhouette", "SSE"))
    for i, col in enumerate(["Silhouette", "SSE"], start=1):
        fig.add_trace(go.Bar(x=s["Scaling"], y=s[col], marker_color=COLORS[2:5],
                             text=s[col].round(3), textposition="outside",
                             showlegend=False), row=1, col=i)
    show(fig, 400)
    note("SSE is measured in the units of the scaled data, so it is not "
         "comparable between scalings. Use the Silhouette score to compare "
         "them.")
    table(s.round(4))


# ======================================================================
# App shell
# ======================================================================
st.markdown(CSS, unsafe_allow_html=True)


def clear_results():
    for key in ("res_seg", "res_out", "res_basket", "res_cmp"):
        st.session_state.pop(key, None)


st.sidebar.markdown(
    '<div class="brand"><div class="logo">🛍️</div><div>'
    '<div class="name">Retail Analytics</div>'
    '<div class="tag">Data Mining Project</div></div></div>',
    unsafe_allow_html=True)

st.sidebar.markdown('<div class="side-title">Navigation</div>',
                    unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")

st.sidebar.markdown('<div class="side-title">Data</div>',
                    unsafe_allow_html=True)
source = st.sidebar.radio("Data source", ["Default dataset", "Upload CSV"],
                          on_change=clear_results)

try:
    if source == "Default dataset":
        if not DEFAULT_PATH.exists():
            st.error(f"Default dataset not found at `{DEFAULT_PATH}`. Put "
                     "purchase_data.csv inside the data/ folder or upload a "
                     "CSV.")
            st.stop()
        df = load_default()
        data_key = f"default|{len(df)}"
    else:
        uploaded = st.sidebar.file_uploader("Upload a CSV file", type="csv",
                                            on_change=clear_results)
        if uploaded is None:
            empty_state("📤", "Upload a CSV to begin",
                        "Required columns: " + ", ".join(REQUIRED_COLUMNS))
            st.stop()
        df = load_upload(uploaded.getvalue())
        data_key = f"upload|{uploaded.name}|{len(df)}"
    rfm = compute_rfm(df, data_key)
except ValueError as err:
    st.error(str(err))
    st.stop()

st.markdown(
    '<div class="hero"><h1>Customer Behavior & Market Basket Analytics</h1>'
    '<p>Explore sales, segment customers, spot unusual buyers and discover '
    'what products are bought together.</p><div class="pills">'
    f'<span class="pill">{len(df):,} purchase lines</span>'
    f'<span class="pill">{len(rfm):,} customers</span>'
    f'<span class="pill">{df["InvoiceDate"].min():%b %Y} – '
    f'{df["InvoiceDate"].max():%b %Y}</span>'
    '<span class="pill">Outliers · Clustering · Apriori</span></div></div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------- pages
if page == PAGES[0]:
    page_overview(df, rfm, overview_data(df, data_key))

elif page == PAGES[1]:
    st.sidebar.markdown('<div class="side-title">Segmentation settings</div>',
                        unsafe_allow_html=True)
    method = st.sidebar.selectbox("Method", CLUSTER_METHODS, key="seg_method")
    k = st.sidebar.slider("Number of clusters (k)", 2, 8, 4, key="seg_k")
    scaling = st.sidebar.selectbox(
        "Scaling", ["StandardScaler", "MinMaxScaler", "None"], key="seg_scale")
    log_m = st.sidebar.checkbox("Log-transform Monetary", value=True,
                                key="seg_log")
    link = "ward"
    if method == "Hierarchical":
        link = st.sidebar.selectbox(
            "Linkage", ["ward", "complete", "average", "single"],
            key="seg_link")
    run = st.sidebar.button("🚀 Run segmentation", key="run_seg")
    section("Customer segmentation",
            "Group customers by Recency, Frequency and Monetary value.")
    if run:
        with st.spinner("Clustering customers..."):
            st.session_state["res_seg"] = run_clustering(
                rfm, method, k, scaling, log_m, link)
    if "res_seg" in st.session_state:
        render_segments(st.session_state["res_seg"])
    else:
        empty_state("🧩", "Ready to segment",
                    "Pick a method and its parameters in the sidebar, then "
                    "press Run segmentation.")

elif page == PAGES[2]:
    st.sidebar.markdown('<div class="side-title">Detection settings</div>',
                        unsafe_allow_html=True)
    method = st.sidebar.selectbox("Method", OUTLIER_METHODS, key="out_method")
    feature = st.sidebar.selectbox("Feature",
                                   ["Monetary", "Frequency", "Recency"],
                                   key="out_feature")
    if method == "IQR":
        thr = st.sidebar.slider("IQR multiplier", 0.5, 3.0, 1.5, 0.25,
                                key="out_iqr")
    else:
        thr = st.sidebar.slider("Threshold (k)", 1.0, 5.0,
                                3.0 if method == "Z-Score" else 2.0, 0.5,
                                key=f"out_k_{method}")
    run = st.sidebar.button("🚀 Detect outliers", key="run_out")
    section("Outlier radar",
            "Find customers whose behaviour is unusually high or low.")
    if run:
        with st.spinner("Scanning customers..."):
            st.session_state["res_out"] = run_outliers(rfm, method, feature,
                                                       thr)
    if "res_out" in st.session_state:
        render_outliers(st.session_state["res_out"])
    else:
        empty_state("🚨", "Nothing scanned yet",
                    "Choose a method, a feature and a threshold, then press "
                    "Detect outliers.")

elif page == PAGES[3]:
    st.sidebar.markdown('<div class="side-title">Apriori settings</div>',
                        unsafe_allow_html=True)
    st.sidebar.selectbox("Method", ["Apriori"], key="bk_method")
    countries = ["ALL"] + sorted(df["Country"].unique().tolist())
    country = st.sidebar.selectbox("Country", countries, key="bk_country")
    top_n = st.sidebar.slider("Top N products", 50, 500, 200, 25,
                              key="bk_topn")
    min_sup = st.sidebar.slider("Min support", 0.01, 0.10, 0.02, 0.005,
                                format="%.3f", key="bk_sup")
    min_conf = st.sidebar.slider("Min confidence", 0.10, 1.00, 0.40, 0.05,
                                 key="bk_conf")
    min_lift = st.sidebar.slider("Min lift", 1.0, 10.0, 1.0, 0.5,
                                 key="bk_lift")
    max_len = st.sidebar.slider("Max itemset length", 2, 4, 3, key="bk_len")
    run = st.sidebar.button("🚀 Find rules", key="run_bk")
    section("Market basket analysis",
            "Discover which products are frequently bought together.")
    if run:
        try:
            with st.spinner("Mining frequent itemsets..."):
                st.session_state["res_basket"] = run_apriori(
                    df, country, top_n, min_sup, min_conf, min_lift, max_len)
        except ValueError as err:
            st.session_state.pop("res_basket", None)
            st.error(str(err))
    if "res_basket" in st.session_state:
        render_basket(st.session_state["res_basket"])
    else:
        empty_state("🛒", "No rules yet",
                    "Set the support, confidence and lift thresholds, then "
                    "press Find rules.")

else:
    st.sidebar.markdown('<div class="side-title">Comparison settings</div>',
                        unsafe_allow_html=True)
    k = st.sidebar.slider("Number of clusters (k)", 2, 8, 4, key="cmp_k")
    run = st.sidebar.button("🚀 Run comparison", key="run_cmp")
    section("Model comparison",
            "Compare outlier methods, clustering methods and scaling choices "
            "side by side.")
    if run:
        with st.spinner("Running all models..."):
            st.session_state["res_cmp"] = run_comparison(rfm, k)
    if "res_cmp" in st.session_state:
        render_comparison(st.session_state["res_cmp"])
    else:
        empty_state("⚖️", "Nothing to compare yet",
                    "Choose k and press Run comparison.")

st.markdown('<div class="foot">Built with Streamlit · Plotly · scikit-learn · '
            'mlxtend</div>', unsafe_allow_html=True)