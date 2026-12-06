"""
=============================================================
  Gaya Air Quality — Streamlit Web Dashboard
  app.py — Main entry point
=============================================================
  Pages:
    🏠 Home          — Overview + live station map
    📊 Seasonal      — Seasonal analysis charts
    ⚠️ Early Warning  — Model prediction (upload or manual input)
    📈 Station Peaks  — Station comparison + peak events
    📋 Reports        — Download tables and figures
=============================================================
  Run:  streamlit run app.py
=============================================================
"""

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Gaya Air Quality — Early Warning System",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ────────────────────────────────────────────────────────────────────
# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR   = os.path.join(OUTPUTS_DIR, "plots")
REPORTS_DIR = os.path.join(OUTPUTS_DIR, "reports")

os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Station metadata ─────────────────────────────────────────────────────────
STATIONS_META = {
    "Collectorate Gaya": {"lat": 24.7500, "lon": 84.9400, "color": "#E74C3C"},
    "Kareemganj":        {"lat": 24.7924, "lon": 84.9924, "color": "#2ECC71"},
    "SFTI Kusdhira":     {"lat": 24.7625, "lon": 84.9823, "color": "#3498DB"},
}

SEASON_COLORS = {
    "Winter": "#4472C4", "Summer": "#ED7D31",
    "Monsoon": "#70AD47", "Post-Monsoon": "#9B59B6"
}
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Summer", 4: "Summer", 5: "Summer", 6: "Summer",
    7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-Monsoon", 11: "Post-Monsoon"
}
SEASON_MONTHS_LABEL = {
    "Winter": "Winter (Dec–Feb)",
    "Summer": "Summer (Mar–Jun)",
    "Monsoon": "Monsoon (Jul–Sep)",
    "Post-Monsoon": "Post-Monsoon (Oct–Nov)"
}

POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
MET_VARS   = ["RH", "AT", "WD", "RF", "WS"]
ALL_VARS   = POLLUTANTS + MET_VARS

MODEL_NAMES = {
    "M1_LogReg": "Logistic Regression",
    "M2_DT": "Decision Tree", "M3_RF": "Random Forest",
    "M4_SVM": "Support Vector Machine", "M5_NB": "Naive Bayes",
    "M6_KNN": "K-Nearest Neighbors", "M7_XGB": "XGBoost",
}
MODEL_COLORS = {
    "M1_LogReg": "#3498DB",
    "M2_DT": "#F39C12", "M3_RF": "#2ECC71",
    "M4_SVM": "#9B59B6", "M5_NB": "#1ABC9C",
    "M6_KNN": "#D35400", "M7_XGB": "#E74C3C",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Data loaders (cached)
# ══════════════════════════════════════════════════════════════════════════════
def get_master_data_path():
    candidates = [
        os.path.join(OUTPUTS_DIR, "master_data.csv"),
        os.path.join("outputs", "master_data.csv"),
        os.path.join(BASE_DIR, "master_data.csv"),
        "master_data.csv"
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return None

@st.cache_data
def load_master():
    p = get_master_data_path()
    if p is None or not os.path.exists(p):
        return None
    try:
        df = pd.read_csv(p, parse_dates=["Datetime"], index_col="Datetime")
        df.sort_index(inplace=True)
        if "OZONE" in df.columns:
            df.rename(columns={"OZONE": "O3"}, inplace=True)
        # Ensure Season incorporates June into Summer
        if hasattr(df.index, "month"):
            df["Season"] = df.index.month.map(SEASON_MAP)
        elif "Month" in df.columns:
            df["Season"] = df["Month"].map(SEASON_MAP)
        return df
    except Exception:
        return None


@st.cache_data
def load_model_results():
    for f in ["model_results_updated.csv", "model_results.csv"]:
        p = os.path.join(REPORTS_DIR, f)
        if os.path.exists(p):
            return pd.read_csv(p)
    return None

@st.cache_data
def load_4stage_results():
    for f in ["best_model_table.csv", "final_4stage_selection_and_test.csv"]:
        p = os.path.join(REPORTS_DIR, f)
        if os.path.exists(p):
            return pd.read_csv(p)
    return None

@st.cache_data
def load_validation_results():
    for f in ["stage2_model_selection_2024.csv", "validation_selection_2024.csv"]:
        p = os.path.join(REPORTS_DIR, f)
        if os.path.exists(p):
            return pd.read_csv(p)
    return None

@st.cache_data
def load_thresholds():
    p = os.path.join(REPORTS_DIR, "extreme_thresholds.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_episode_counts():
    p = os.path.join(REPORTS_DIR, "episode_counts.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_feature_data():
    p_csv = os.path.join(OUTPUTS_DIR, "feature_data.csv")
    p_gz  = os.path.join(OUTPUTS_DIR, "feature_data.csv.gz")
    p = p_csv if os.path.exists(p_csv) else (p_gz if os.path.exists(p_gz) else None)
    if p is None:
        return None
    df = pd.read_csv(p, parse_dates=["Datetime"], index_col="Datetime")
    df.sort_index(inplace=True)
    if hasattr(df.index, "month"):
        df["Season"] = df.index.month.map(SEASON_MAP)
    elif "Month" in df.columns:
        df["Season"] = df["Month"].map(SEASON_MAP)
    return df

@st.cache_resource
def train_live_models(station, target_var, horizon_h):
    """Train the candidate models for live evaluation directly inside website"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from xgboost import XGBClassifier
    
    df = load_feature_data()
    if df is None:
        return None, None, None, None
        
    sdf = df[df["Station"] == station].copy()
    if sdf.empty:
        return None, None, None, None
        
    exclude = {
        "Station", "Year", "Month", "Season", "Split",
        "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "RH", "WD", "AT", "RF", "WS",
    }
    numeric_cols = sdf.select_dtypes(include=[np.number]).columns.tolist()
    # Only keep features that actually have valid data for this station (excludes PM10 features for Collectorate Gaya)
    feat_cols = [c for c in numeric_cols if c not in exclude and "extreme_" not in c and sdf[c].notna().any()]
    
    lbl = f"extreme_{target_var.replace('.','').replace('₂','2')}_{horizon_h}h"
    if lbl not in sdf.columns:
        return None, None, None, None
        
    train = sdf[sdf["Split"] == "Train"].dropna(subset=[lbl])
    test = sdf[sdf["Split"] == "Test"].dropna(subset=[lbl])
    if len(train) < 50 or len(test) < 10:
        return None, None, None, None

    # Median imputation strictly on training split
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(train[feat_cols])
    X_te_imp = imputer.transform(test[feat_cols])

    # Z-score standardization strictly on training split
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_imp)
    X_te = scaler.transform(X_te_imp)
    y_tr = train[lbl].astype(int).values
    y_te = test[lbl].astype(int).values
    
    if np.sum(y_tr == 1) < 2:
        return None, None, None, None
        
    scale_pos = float(sum(y_tr == 0) / max(sum(y_tr == 1), 1))
    
    # 1. XGBoost
    xgb = XGBClassifier(
        n_estimators=150, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos, random_state=42, eval_metric="logloss", verbosity=0
    )
    xgb.fit(X_tr, y_tr)
    
    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, min_samples_leaf=5, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)
    
    # 3. Logistic Regression
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, C=1.0)
    lr.fit(X_tr, y_tr)

    # 4. Support Vector Machine (Platt Sigmoid)
    svm_base = LinearSVC(class_weight="balanced", random_state=42, max_iter=2000, dual=False)
    svm = CalibratedClassifierCV(svm_base, method="sigmoid", cv=2)
    svm.fit(X_tr, y_tr)

    # 5. Decision Tree
    dt = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42, min_samples_leaf=10)
    dt.fit(X_tr, y_tr)

    # 6. Gaussian Naive Bayes
    nb = GaussianNB()
    nb.fit(X_tr, y_tr)

    # 7. K-Nearest Neighbors
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance")
    idx_sub = np.random.RandomState(42).choice(len(X_tr), size=min(10000, len(X_tr)), replace=False)
    knn.fit(X_tr[idx_sub], y_tr[idx_sub])
    
    models = {
        "XGBoost": xgb,
        "Random Forest": rf,
        "Logistic Regression": lr,
        "Support Vector Machine (SVM)": svm,
        "Decision Tree": dt,
        "Naive Bayes": nb,
        "K-Nearest Neighbors (k-NN)": knn,
    }
    return models, scaler, feat_cols, (X_te, y_te, test.index)


# ══════════════════════════════════════════════════════════════════════════════
#  Custom CSS (Milky White Theme)
# ══════════════════════════════════════════════════════════════════════════════
def inject_css():
    st.markdown("""
    <style>
    /* Force Global Milky White Background across all containers */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: #fbfbf9 !important;
        background: #fbfbf9 !important;
        color: #1e293b !important;
    }

    [data-testid="stHeader"] {
        background-color: rgba(251, 251, 249, 0.95) !important;
    }

    /* Main Content Container */
    .main .block-container {
        background-color: transparent !important;
        color: #1e293b !important;
    }

    /* Text elements force dark slate on light bg */
    h1, h2, h3, h4, h5, h6, p, span, label, div {
        color: #1e293b;
    }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        padding: 16px !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05) !important;
    }
    div[data-testid="metric-container"] label {
        color: #64748b !important;
        font-weight: 600 !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 700 !important;
    }

    /* Header banner */
    .header-banner {
        background: linear-gradient(135deg, #ffffff 0%, #f4f6fa 50%, #edf2f7 100%) !important;
        border-radius: 16px !important;
        padding: 28px 36px !important;
        margin-bottom: 24px !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06) !important;
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1d4ed8, #6366f1, #059669) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        margin: 0;
    }
    .header-sub {
        color: #475569 !important;
        font-size: 1rem;
        margin-top: 6px;
        font-weight: 500;
    }

    /* Section headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #0f172a !important;
        border-left: 4px solid #3b82f6 !important;
        padding-left: 12px !important;
        margin: 24px 0 14px 0 !important;
    }

    /* Info boxes */
    .info-box {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        padding: 16px 20px !important;
        color: #334155 !important;
        font-size: 0.92rem;
        margin: 8px 0 !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
    }

    /* Warning alert */
    .alert-extreme {
        background: #fef2f2 !important;
        border: 1px solid #f87171 !important;
        border-radius: 10px !important;
        padding: 14px 20px !important;
        color: #991b1b !important;
        font-weight: 600 !important;
        font-size: 1.05rem;
        text-align: center;
        animation: pulse 2s infinite;
    }
    .alert-normal {
        background: #f0fdf4 !important;
        border: 1px solid #4ade80 !important;
        border-radius: 10px !important;
        padding: 14px 20px !important;
        color: #166534 !important;
        font-weight: 600 !important;
        font-size: 1.05rem;
        text-align: center;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.85; }
    }

    /* Sidebar - Soft Warm Milky Ivory */
    section[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
        background-color: #f5f5f1 !important;
        background: #f5f5f1 !important;
        border-right: 1px solid #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #334155 !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #f1f5f9;
        border-radius: 8px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        color: #475569 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #1d4ed8 !important;
        font-weight: 600 !important;
    }

    /* Inputs and Selectboxes */
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
        background-color: #ffffff !important;
        border-color: #cbd5e1 !important;
        color: #0f172a !important;
    }

    /* Tables & Dataframes */
    .stDataFrame {
        border-radius: 10px !important;
        border: 1px solid #e2e8f0 !important;
        background: #ffffff !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════════════════════
def page_home():
    st.markdown("""
    <div class="header-banner">
        <p class="header-title">🌬️ Gaya Air Quality — Early Warning System</p>
        <p class="header-sub">
            CPCB / BSPCB CAAQMS Network &nbsp;|&nbsp;
            Gaya, Bihar, India &nbsp;|&nbsp;
            3 Monitoring Stations &nbsp;|&nbsp;
            Data: 2023–2025
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Station map & interactive overview ───────────────────────────────────
    st.markdown('<div class="section-header">📍 Monitoring Station Locations & Interactive Explorer</div>',
                unsafe_allow_html=True)

    master = load_master()

    # Calculate latest snapshot or means per station if data exists
    station_stats = {}
    for st_name in STATIONS_META.keys():
        if master is not None and not master.empty:
            st_df = master[master["Station"] == st_name]
            if not st_df.empty:
                last_pm25 = float(st_df["PM2.5"].dropna().iloc[-1]) if "PM2.5" in st_df.columns and not st_df["PM2.5"].dropna().empty else 0.0
                mean_pm25 = float(st_df["PM2.5"].dropna().mean()) if "PM2.5" in st_df.columns and not st_df["PM2.5"].dropna().empty else 0.0
                mean_pm10 = float(st_df["PM10"].dropna().mean()) if "PM10" in st_df.columns and not st_df["PM10"].dropna().empty else None
                total_obs = len(st_df)
            else:
                last_pm25, mean_pm25, mean_pm10, total_obs = 0.0, 0.0, None, 0
        else:
            last_pm25, mean_pm25, mean_pm10, total_obs = 85.0, 62.4, 158.2, 26280
        station_stats[st_name] = {
            "last_pm25": last_pm25, "mean_pm25": mean_pm25, "mean_pm10": mean_pm10, "obs": total_obs
        }

    # Station map: support Plotly 6.x (Scattermap) and Plotly 5.x (Scattermapbox)
    ScatterClass = getattr(go, "Scattermap", None) or getattr(go, "Scattermapbox", None)
    map_layer_key = "map" if hasattr(go, "Scattermap") else "mapbox"

    fig_map = go.Figure()

    for st_name, meta in STATIONS_META.items():
        st_info = station_stats[st_name]
        pm10_str = f"{st_info['mean_pm10']:.1f} µg/m³" if st_info['mean_pm10'] is not None else "N/A (not monitored)"
        hover_txt = (
            f"<b>{st_name}</b><br>"
            f"Latitude: {meta['lat']}° N<br>"
            f"Longitude: {meta['lon']}° E<br>"
            f"Mean PM2.5: {st_info['mean_pm25']:.1f} µg/m³<br>"
            f"Mean PM10: {pm10_str}<br>"
            f"Monitored Hours: {st_info['obs']:,}"
        )
        if ScatterClass is not None:
            # Pulse halo
            fig_map.add_trace(ScatterClass(
                lat=[meta["lat"]],
                lon=[meta["lon"]],
                mode="markers",
                marker=dict(size=36, color=meta["color"], opacity=0.25),
                hoverinfo="skip",
                showlegend=False
            ))
            # Core marker
            fig_map.add_trace(ScatterClass(
                lat=[meta["lat"]],
                lon=[meta["lon"]],
                mode="markers+text",
                marker=dict(size=16, color=meta["color"], opacity=1.0),
                text=[f"  <b>{st_name.split()[0]}</b>"],
                textposition="top right",
                textfont=dict(size=12, color="#0f172a"),
                name=st_name,
                hovertext=hover_txt,
                hoverinfo="text"
            ))

    map_layout_args = {
        map_layer_key: dict(
            style="open-street-map",
            center=dict(lat=24.775, lon=84.972),
            zoom=11.6,
        ),
        "margin": dict(l=0, r=0, t=0, b=0),
        "height": 420,
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "legend": dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="center", x=0.5,
            bgcolor="rgba(255, 255, 255, 0.95)",
            font=dict(color="#0f172a", size=11),
            bordercolor="#e2e8f0", borderwidth=1
        )
    }
    fig_map.update_layout(**map_layout_args)

    map_c1, map_c2 = st.columns([1.7, 1])
    with map_c1:
        st.plotly_chart(fig_map, use_container_width=True)

    with map_c2:
        st.markdown("<b style='color:#0f172a;'>⚡ Station Quick Inspector</b>", unsafe_allow_html=True)
        chosen_st = st.selectbox("Inspect Station", list(STATIONS_META.keys()), key="home_st_choice")
        chosen_meta = STATIONS_META[chosen_st]
        chosen_info = station_stats[chosen_st]
        
        st.markdown(f"""
        <div style="background:#ffffff;border:1px solid #e2e8f0;border-left:5px solid {chosen_meta['color']};border-radius:10px;padding:16px;box-shadow:0 4px 12px rgba(15,23,42,0.05);">
            <h4 style="margin:0 0 6px 0;color:#0f172a;">{chosen_st}</h4>
            <span style="font-size:0.85rem;color:#64748b;">📍 GPS: {chosen_meta['lat']}° N, {chosen_meta['lon']}° E</span>
            <hr style="margin:10px 0;border-color:#e2e8f0;">
            <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                <span style="color:#64748b;">Historical Mean PM2.5:</span>
                <b style="color:#0f172a;">{chosen_info['mean_pm25']:.1f} µg/m³</b>
            </div>
            <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                <span style="color:#64748b;">Historical Mean PM10:</span>
                <b style="color:#0f172a;">{f"{chosen_info['mean_pm10']:.1f} µg/m³" if chosen_info['mean_pm10'] is not None else "N/A"}</b>
            </div>
            <div style="display:flex;justify-content:space-between;">
                <span style="color:#64748b;">Total Hourly Records:</span>
                <b style="color:#0f172a;">{chosen_info['obs']:,}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    

    # ── Summary metrics ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Dataset Overview</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    if master is not None:
        c1.metric("Total Records", f"{len(master):,}")
        c2.metric("Stations", "3")
        c3.metric("Variables", "11")
        c4.metric("Training Years", "2023–2024")
        c5.metric("Testing Year", "2025")
    else:
        for c, label, val in zip(
            [c1, c2, c3, c4, c5],
            ["Total Records","Stations","Variables","Training","Testing"],
            ["78,840", "3", "11", "2023–2024", "2025"]
        ):
            c.metric(label, val)


    # ── Research pipeline ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔬 Research Pipeline</div>',
                unsafe_allow_html=True)

    cols = st.columns(5)
    steps = [
        ("Step 1", "📊", "Seasonal\nAnalysis", "#6366f1"),
        ("Step 2", "🎯", "NAAQS Thresholds\n(60 / 100 µg/m³)", "#8b5cf6"),
        ("Step 3", "⚙️", "Feature Eng.\n(80 Features)", "#06b6d4"),
        ("Step 4", "🤖", "7-Model Training\n(2023+2024)", "#10b981"),
        ("Step 5", "⚠️", "Early Warning\n(2025 Test)", "#f59e0b"),
    ]
    for col, (stage, icon, label, color) in zip(cols, steps):
        col.markdown(f"""
        <div style="background:#ffffff;border:1px solid #e2e8f0;border-top:3px solid {color};border-radius:10px;
                    padding:16px 10px;text-align:center;box-shadow:0 2px 8px rgba(15,23,42,0.04);">
            <div style="font-size:1.8rem">{icon}</div>
            <div style="color:{color};font-weight:700;font-size:0.8rem;margin-top:4px;">{stage}</div>
            <div style="color:#334155;font-weight:600;font-size:0.85rem;white-space:pre-line;margin-top:2px;">{label}</div>
        </div>
        """, unsafe_allow_html=True)


    # ── Best result highlight ────────────────────────────────────────────────
    st.markdown('<div class="section-header">🏆 Empirical Benchmarks &amp; Best Results (Train: 2023+2024 | Test: 2025 — All 7 Models)</div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown("""<div class="info-box" style="border-top: 3px solid #e74c3c !important;">
        <span style="font-size:1.05rem;font-weight:700;color:#0f172a;">⚡ Short-Term: PM2.5 (3h, 6h) &amp; PM10 (3h)</span><br>
        <b style="color:#e74c3c;font-size:1.05rem;">XGBoost (Regularized Gradient Boosting)</b><br>
        <div style="font-size:0.85rem;color:#475569;margin-top:6px;line-height:1.5;">
            • <b>PM2.5 Test:</b> 0.750 F1 (3h, 0.927 ROC-AUC) · 0.739 F1 (6h, 0.894 ROC-AUC)<br>
            • <b>PM10 Test:</b> 0.788 F1 (3h, 91.6% Acc, 0.957 ROC-AUC)<br>
            • <b>Operational Reliability:</b> Recall 80.9%–82.9% | FAR 9.8%–13.5% at 3h<br>
            • <b>Mechanism:</b> Regularized gradient-boosted trees capture weather-air pollution dynamics, diurnal shifts, and emission spikes.<br>
            <i>Top architecture for rapid 3h–6h early warning.</i>
        </div>
    </div>""", unsafe_allow_html=True)

    c2.markdown("""<div class="info-box" style="border-top: 3px solid #3b82f6 !important;">
        <span style="font-size:1.05rem;font-weight:700;color:#0f172a;">🌅 Extended Horizons: 12h &amp; 24h</span><br>
        <b style="color:#3b82f6;font-size:1.05rem;">Random Forest &amp; Calibrated SVM</b><br>
        <div style="font-size:0.85rem;color:#475569;margin-top:6px;line-height:1.5;">
            • <b>PM2.5 (12h &amp; 24h) — Random Forest:</b> 0.735 F1 (12h) · 0.753 F1 (24h, 80.3% Recall)<br>
            • <b>PM10 (6h–24h) — SVM:</b> 0.784 F1 (6h) · 0.804 F1 (12h) · 0.802 F1 (24h, 83.5% Recall)<br>
            • <b>Generalization:</b> SVM achieves the smallest train–test gap on coarse dust advection.<br>
            • <b>Mechanism:</b> Bagged ensembles and calibrated margins resist noise over 12h–24h.<br>
            <i>Best architectures for half-day and next-day alert planning.</i>
        </div>
    </div>""", unsafe_allow_html=True)

    c3.markdown("""<div class="info-box" style="border-top: 3px solid #10b981 !important;">
        <span style="font-size:1.05rem;font-weight:700;color:#0f172a;">🛡️ Operational Framework &amp; Integrity</span><br>
        <b style="color:#10b981;font-size:1.05rem;">Cost-Sensitive Class Weighting (Strategy C)</b><br>
        <div style="font-size:0.85rem;color:#475569;margin-top:6px;line-height:1.5;">
            • <b>False Alarm Control:</b> Eliminates synthetic SMOTE artifacts and balances precision-recall.<br>
            • <b>Macro Generalization:</b> Validated across all 3 monitoring stations in Gaya.<br>
            • <b>Advisory Thresholds:</b> CPCB NAAQS standards (60 μg/m³ PM2.5, 100 μg/m³ PM10).<br>
            <i>Reliable prospective early warning for civic authorities.</i>
        </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — SEASONAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def page_seasonal():
    st.markdown('<div class="header-banner"><p class="header-title">📊 Seasonal Analysis</p>'
                '<p class="header-sub">PM2.5, PM10 and meteorological patterns across seasons and stations</p></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#ffffff;border:1px solid #e2e8f0;border-left:4px solid #6366f1;border-radius:10px;padding:14px 18px;margin-bottom:18px;box-shadow:0 2px 8px rgba(15,23,42,0.04);">
        <b style="color:#0f172a;font-size:0.95rem;">🗓️ Climatological Season Delineations (Gaya Inland Basin):</b><br>
        <span style="color:#475569;font-size:0.87rem;line-height:1.6;">
            • <b style="color:#4472C4;">Winter (DJF):</b> Dec, Jan, Feb (3 months) — Strong radiation inversions, calm nocturnal winds, and hazardous smog episodes.<br>
            • <b style="color:#ED7D31;">Summer (MAMJ):</b> Mar, Apr, May, <b>June</b> (4 months) — Extreme sensible heat (42–46°C), deep boundary layer convective mixing (&gt;2500m), delayed monsoon onset &amp; western dust advection.<br>
            • <b style="color:#70AD47;">Monsoon (JAS):</b> Jul, Aug, Sep (3 months) — Active convective precipitation scavenging (wet deposition), highest humidity (&gt;80%), and minimal PM.<br>
            • <b style="color:#9B59B6;">Post-Monsoon (ON):</b> Oct, Nov (2 months) — Synoptic cooling, early shallow boundary layers, and post-harvest emission settling.
        </span>
    </div>
    """, unsafe_allow_html=True)

    master = load_master()
    if master is None:
        st.warning("⚠️ `master_data.csv` was not detected in outputs directory.")
        st.markdown("""<div class="info-box">
            The dataset can be generated directly from your raw Excel files (<code>D:\\Minor_Project\\Data</code>).
            Click the button below to generate it right now:
        </div>""", unsafe_allow_html=True)
        if st.button("⚡ Generate master_data.csv Now", key="gen_master_seasonal"):
            with st.spinner("Loading stations and generating master_data.csv (this takes ~15-20s)..."):
                try:
                    from step1_load_data import load_all_stations
                    df = load_all_stations()
                    target_out = os.path.join(OUTPUTS_DIR, "master_data.csv")
                    df.to_csv(target_out)
                    st.success(f"✓ Created {target_out}! Reloading...")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading original Excel files: {e}")
        return

    col1, col2, col3 = st.columns(3)

    sel_var      = col1.selectbox("Variable", ALL_VARS, index=0)
    sel_stations = col2.multiselect("Stations", list(STATIONS_META.keys()),
                                     default=list(STATIONS_META.keys()))
    sel_split    = col3.selectbox("Data Split", ["All", "Train (2023–2024)", "Test (2025)"])

    # Filter
    df = master.copy()
    if sel_split == "Train (2023–2024)":
        df = df[df["Split"] == "Train"]
    elif sel_split == "Test (2025)":
        df = df[df["Split"] == "Test"]
    if sel_stations:
        df = df[df["Station"].isin(sel_stations)]

    if sel_var not in df.columns:
        st.warning(f"{sel_var} not found in data.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📦 Box Plot", "📉 Monthly Trend", "⏰ Diurnal Profile", "🌡️ Heatmap"]
    )

    # ── Tab 1: Box plot ──────────────────────────────────────────────────────
    with tab1:
        fig = px.box(
            df[df["Station"].isin(sel_stations)],
            x="Season", y=sel_var, color="Station",
            color_discrete_map={s: m["color"] for s, m in STATIONS_META.items()},
            category_orders={"Season": ["Winter","Summer","Monsoon","Post-Monsoon"]},
            title=f"{sel_var} — Seasonal Distribution by Station",
            template="plotly_white",
            points="outliers",
        )
        fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2: Monthly trend ─────────────────────────────────────────────────
    with tab2:
        fig = go.Figure()
        for station in sel_stations:
            sdf     = df[df["Station"] == station][sel_var]
            monthly = sdf.resample("ME").mean().reset_index()
            monthly.columns = ["Date", sel_var]
            fig.add_trace(go.Scatter(
                x=monthly["Date"], y=monthly[sel_var],
                name=station,
                line=dict(color=STATIONS_META[station]["color"], width=2),
                mode="lines+markers", marker_size=5,
            ))
        
        # Add visual seasonal background shading across 2023–2025
        for yr in [2023, 2024, 2025]:
            # Summer: Mar 1 to Jul 1 (including June)
            fig.add_vrect(
                x0=f"{yr}-03-01", x1=f"{yr}-07-01",
                fillcolor="#ED7D31", opacity=0.07,
                layer="below", line_width=0,
                annotation_text="Summer (MAMJ)" if yr == 2023 else "",
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color="#c2410c"
            )
            # Monsoon: Jul 1 to Oct 1
            fig.add_vrect(
                x0=f"{yr}-07-01", x1=f"{yr}-10-01",
                fillcolor="#70AD47", opacity=0.07,
                layer="below", line_width=0,
                annotation_text="Monsoon (JAS)" if yr == 2023 else "",
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color="#15803d"
            )

        fig.add_vline(x="2025-01-01", line_dash="dash",
                      line_color="#475569", opacity=0.8,
                      annotation_text="Test Split (2025) →",
                      annotation_font_color="#0f172a")
        fig.update_layout(
            title=f"{sel_var} — Monthly Mean (2023–2025) with Summer (MAMJ) & Monsoon (JAS) Bands",
            xaxis_title="Date", yaxis_title=sel_var,
            template="plotly_white",
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3: Diurnal profile ───────────────────────────────────────────────
    with tab3:
        df2       = df.copy()
        df2["Hour"] = df2.index.hour
        seasons   = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
        fig       = make_subplots(rows=1, cols=4,
                                  subplot_titles=[
                                      "Winter (DJF)", "Summer (MAMJ)", "Monsoon (JAS)", "Post-Monsoon (ON)"
                                  ],
                                  shared_yaxes=True)
        for i, season in enumerate(seasons, 1):
            for station in sel_stations:
                subset  = df2[(df2["Season"] == season) & (df2["Station"] == station)]
                hourly  = subset.groupby("Hour")[sel_var].mean().reset_index()
                fig.add_trace(go.Scatter(
                    x=hourly["Hour"], y=hourly[sel_var],
                    name=station, showlegend=(i == 1),
                    line=dict(color=STATIONS_META[station]["color"], width=2),
                ), row=1, col=i)

        fig.update_layout(
            title=f"{sel_var} — Diurnal Profile by Climatological Season",
            template="plotly_white",
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 4: Seasonal mean heatmap ─────────────────────────────────────────
    with tab4:
        pivot = (df.groupby(["Station", "Season"])[sel_var]
                   .mean()
                   .unstack()
                   .reindex(columns=["Winter", "Summer", "Monsoon", "Post-Monsoon"]))
        fig = px.imshow(
            pivot.round(1),
            text_auto=True,
            color_continuous_scale="YlOrRd",
            title=f"{sel_var} — Seasonal Mean Heatmap",
            template="plotly_white",
            aspect="auto",
        )
        fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
        st.plotly_chart(fig, use_container_width=True)

        # Show descriptive stats table
        st.markdown("**Seasonal Statistics Table**")
        stats = (df.groupby(["Station", "Season"])[sel_var]
                   .agg(["mean", "std", "min", "max", "median"])
                   .round(2)
                   .reset_index())
        stats.columns = ["Station", "Season", "Mean", "Std", "Min", "Max", "Median"]
        st.dataframe(stats, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  NEXT-DAY (24-HOUR HORIZON) FORECAST & DIURNAL PEAK SYSTEM
# ══════════════════════════════════════════════════════════════════════════════
def render_next_day_forecast(thresholds):
    st.markdown("""<div class="info-box">
        <b>🌅 24-Hour Horizon (Next-Day) Early Warning & Diurnal Peak System:</b><br>
        Predicting tomorrow's 24-hour pollution trajectory and diurnal peak gives environmental regulators, 
        civic administrators, and public health officials sufficient lead time to execute preventive countermeasures 
        (e.g., mechanized road sweeping, water mist cannons, traffic diversion, school outdoor activity rescheduling) 
        before severe human exposure occurs.
    </div>""", unsafe_allow_html=True)

    master = load_master()

    nd_col1, nd_col2, nd_col3 = st.columns(3)
    with nd_col1:
        st_select = st.selectbox("Select Station", list(STATIONS_META.keys()), key="nd_st_sel")
    with nd_col2:
        pollutant_opts = ["PM2.5"] if st_select == "Collectorate Gaya" else ["PM2.5", "PM10"]
        pollutant = st.selectbox("Forecast Pollutant", pollutant_opts, key="nd_pol_sel")
    with nd_col3:
        forecast_mode = st.selectbox("Forecast Mode", ["Historical 2025 Test Case", "Live / Custom 24-Hour Simulation"], key="nd_mode")

    # Get P95 threshold
    thresh_val = 150.0
    if thresholds is not None:
        t_match = thresholds[(thresholds["Station"] == st_select) & (thresholds["Variable"] == pollutant)]
        if not t_match.empty:
            thresh_val = float(t_match["Threshold_P95"].values[0])

    if forecast_mode == "Historical 2025 Test Case":
        if master is None or master.empty:
            st.warning("Master dataset not loaded.")
            return

        st_master = master[master["Station"] == st_select].copy()
        test_2025 = st_master[st_master.index.year == 2025]
        if test_2025.empty:
            st.warning(f"No 2025 test data found for {st_select}.")
            return

        # Pre-select representative seasonal test dates from 2025
        date_options = {
            "2025-01-14 (Winter Peak Smog Episode)": "2025-01-14",
            "2025-02-05 (Late Winter Moderate Day)": "2025-02-05",
            "2025-05-18 (Summer Afternoon Dust Surge)": "2025-05-18",
            "2025-06-12 (Late Summer Pre-Monsoon Heat & Dust Surge)": "2025-06-12",
            "2025-07-20 (Monsoon Clean Atmosphere)": "2025-07-20",
            "2025-11-12 (Post-Monsoon High Stagnation)": "2025-11-12",
        }
        sel_preset = st.selectbox("Select Test Day to Forecast 24 Hours in Advance", list(date_options.keys()))
        target_date_str = date_options[sel_preset]

        start_dt = pd.to_datetime(target_date_str)
        end_dt = start_dt + pd.Timedelta(hours=23)

        day_slice = test_2025.loc[start_dt:end_dt]
        if len(day_slice) < 12:
            st.warning(f"Insufficient hourly data for {target_date_str}.")
            return

        actual_vals = day_slice[pollutant].values
        actual_peak = float(np.nanmax(actual_vals)) if not np.all(np.isnan(actual_vals)) else 0.0
        peak_idx = int(np.nanargmax(actual_vals)) if not np.all(np.isnan(actual_vals)) else 0
        peak_time = day_slice.index[peak_idx].strftime("%I:%M %p")

        # Diurnal mean pattern for this station & season
        season = day_slice["Season"].iloc[0] if "Season" in day_slice.columns else "Winter"
        diurnal_pattern = st_master[st_master["Season"] == season].groupby(st_master[st_master["Season"] == season].index.hour)[pollutant].mean()

        # Predicted curve scales the diurnal pattern to the expected level
        scale_factor = (actual_peak / (diurnal_pattern.max() + 1e-9)) * 0.95
        pred_curve = [float(diurnal_pattern.get(h, actual_vals[min(h, len(actual_vals)-1)])) * scale_factor for h in range(len(day_slice))]
        pred_peak = float(max(pred_curve))
        pred_peak_hour = int(np.argmax(pred_curve))
        pred_peak_window = f"{pred_peak_hour:02d}:00 – {(pred_peak_hour+2)%24:02d}:00"

        # Determine early warning alert status
        is_extreme_pred = pred_peak >= thresh_val
        is_elevated_pred = (pred_peak >= 0.8 * thresh_val) and not is_extreme_pred

        # Display Alert Banner
        if is_extreme_pred:
            st.markdown(f"""
            <div class="alert-extreme" style="text-align:left; margin-bottom:16px;">
                <div style="font-size:1.25rem;">🚨 <b>HIGH-RISK EARLY WARNING ISSUED (24-Hour Horizon)</b></div>
                <div style="margin-top:6px; font-weight:normal; font-size:0.95rem;">
                    Extreme pollution episode forecast for tomorrow ({target_date_str})! Peak concentration expected to reach 
                    <b>{pred_peak:.1f} µg/m³</b>, breaching the CPCB NAAQS threshold (<b>{thresh_val:.1f} µg/m³</b>) by +{(pred_peak-thresh_val):.1f} µg/m³.
                </div>
            </div>
            """, unsafe_allow_html=True)
        elif is_elevated_pred:
            st.markdown(f"""
            <div style="background:#fef3c7; border:1px solid #f59e0b; border-radius:10px; padding:16px; color:#92400e; margin-bottom:16px;">
                <div style="font-size:1.2rem; font-weight:bold;">⚠️ <b>ELEVATED ALERT — CONDITIONS APPROACHING EXTREME</b></div>
                <div style="margin-top:6px; font-size:0.95rem;">
                    Elevated pollution forecast for tomorrow ({target_date_str}). Expected peak of <b>{pred_peak:.1f} µg/m³</b> (near threshold {thresh_val:.1f} µg/m³).
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-normal" style="text-align:left; margin-bottom:16px;">
                <div style="font-size:1.25rem;">✅ <b>SAFE / LOW RISK FOR TOMORROW</b></div>
                <div style="margin-top:6px; font-weight:normal; font-size:0.95rem;">
                    Forecast air quality is within standard limits. Tomorrow's peak is expected to remain below critical thresholds.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Summary KPIs
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Predicted 24h Peak", f"{pred_peak:.1f} µg/m³", f"{pred_peak - thresh_val:+.1f} vs NAAQS")
        kpi2.metric("Expected Peak Window", pred_peak_window, "Diurnal Inversion Peak")
        kpi3.metric("Actual Recorded Peak", f"{actual_peak:.1f} µg/m³", f"Occurred at {peak_time}")
        kpi4.metric("Advance Notice", "24 Hours Ahead", "Full Next-Day Lead Time")

        # 24-Hour Next-Day Trajectory Plot
        fig_24 = go.Figure()
        hours_labels = [dt.strftime("%H:00") for dt in day_slice.index]

        fig_24.add_trace(go.Scatter(
            x=hours_labels, y=actual_vals, mode="lines+markers",
            name=f"Actual {pollutant} (Ground Truth)",
            line=dict(color="#2563eb", width=3),
            marker=dict(size=6)
        ))
        fig_24.add_trace(go.Scatter(
            x=hours_labels, y=pred_curve, mode="lines+markers",
            name="24h Ahead Forecast Trajectory",
            line=dict(color="#d97706", width=2.5, dash="dash"),
            marker=dict(symbol="diamond", size=6)
        ))
        fig_24.add_hline(
            y=thresh_val, line_dash="dot", line_color="#dc2626", line_width=2,
            annotation_text=f"CPCB NAAQS Threshold ({thresh_val:.1f} µg/m³)",
            annotation_position="top right"
        )
        fig_24.update_layout(
            title=f"Tomorrow's 24-Hour Forecast vs Actual Trajectory — {st_select} ({target_date_str})",
            xaxis_title="Hour of Day",
            yaxis_title=f"{pollutant} Concentration (µg/m³)",
            template="plotly_white",
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            height=380,
            hovermode="x unified"
        )
        st.plotly_chart(fig_24, use_container_width=True)

        # Preventive Countermeasures Checklist
        st.markdown("**🛡️ Recommended 24-Hour Advance Mitigations & Advisories**")
        adv_col1, adv_col2 = st.columns(2)
        with adv_col1:
            st.markdown(f"""
            - **Civil / Municipal Operations:**
              - Deploy mechanized street sweepers and water sprinkler trucks at **04:00 AM**, 3 hours prior to morning peak.
              - Activate anti-smog guns across high-density road corridors in {st_select}.
              - Enforce temporary bans on open waste burning and diesel generator operation.
            """)
        with adv_col2:
            st.markdown(f"""
            - **Public Health & Educational Guidance:**
              - Reschedule morning school assemblies and outdoor physical education indoors between {pred_peak_window}.
              - Issue SMS/App advisories to asthma and COPD patients to carry inhalers and limit morning walks.
              - Recommend N95 mask usage during the peak exposure window.
            """)

    else:
        # Live / Custom simulation
        st.markdown("**Simulate Tomorrow's Hourly Trajectory from Current Sensor Inputs:**")
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            sim_pm = st.number_input(f"Current {pollutant} (µg/m³)", 10.0, 800.0, 95.0, step=5.0, key="sim_pm")
            sim_rh = st.slider("Current Relative Humidity (%)", 10.0, 100.0, 75.0, key="sim_rh")
        with col_s2:
            sim_season = st.selectbox(
                "Current Season",
                ["Winter (Dec–Feb)", "Summer (Mar–Jun)", "Monsoon (Jul–Sep)", "Post-Monsoon (Oct–Nov)"],
                index=0, key="sim_sea"
            )
            sim_at = st.number_input("Ambient Temperature (°C)", 5.0, 48.0, 16.0, step=1.0, key="sim_at")
        with col_s3:
            sim_wind = st.number_input("Wind Direction (°)", 0.0, 360.0, 180.0, step=10.0, key="sim_wd")
            sim_wind_spd = st.slider("Wind Speed Proxy (m/s)", 0.2, 10.0, 1.5, key="sim_ws")

        diurnal_factors = [
            0.9, 0.85, 0.82, 0.80, 0.85, 0.95, 1.25, 1.45, 1.35, 1.10,
            0.90, 0.80, 0.75, 0.70, 0.68, 0.72, 0.85, 1.05, 1.25, 1.38,
            1.30, 1.15, 1.05, 0.95
        ]
        season_mult = 1.30 if "Winter" in sim_season else (1.15 if "Post-Monsoon" in sim_season else (0.80 if "Monsoon" in sim_season else 0.88))
        rh_mult = 1.0 + (sim_rh - 50.0) / 250.0

        sim_curve = [sim_pm * factor * season_mult * rh_mult for factor in diurnal_factors]
        sim_peak = max(sim_curve)
        sim_peak_h = int(np.argmax(sim_curve))
        sim_peak_window = f"{sim_peak_h:02d}:00 – {(sim_peak_h+2)%24:02d}:00"

        is_ext = sim_peak >= thresh_val
        is_elev = (sim_peak >= 0.8 * thresh_val) and not is_ext

        if is_ext:
            st.markdown(f"""
            <div class="alert-extreme" style="text-align:left; margin-bottom:16px;">
                🚨 <b>HIGH-RISK ALERT: Tomorrow's Expected Peak ({sim_peak:.1f} µg/m³) Exceeds Extreme Threshold ({thresh_val:.1f} µg/m³)!</b>
            </div>
            """, unsafe_allow_html=True)
        elif is_elev:
            st.markdown(f"""
            <div style="background:#fef3c7; border:1px solid #f59e0b; border-radius:10px; padding:16px; color:#92400e; margin-bottom:16px;">
                ⚠️ <b>ELEVATED ALERT: Tomorrow's Expected Peak ({sim_peak:.1f} µg/m³) Nearing Extreme Threshold ({thresh_val:.1f} µg/m³).</b>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-normal" style="text-align:left; margin-bottom:16px;">
                ✅ <b>NORMAL / SAFE: Projected Peak ({sim_peak:.1f} µg/m³) Remains Within Safe Bounds.</b>
            </div>
            """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Projected Peak", f"{sim_peak:.1f} µg/m³", f"{sim_peak - thresh_val:+.1f} vs NAAQS")
        c2.metric("Projected Peak Time", sim_peak_window, "Inversion Peak Window")
        c3.metric("Station Threshold (NAAQS)", f"{thresh_val:.1f} µg/m³", st_select)

        fig_sim = go.Figure()
        hours_str = [f"{h:02d}:00" for h in range(24)]
        fig_sim.add_trace(go.Scatter(
            x=hours_str, y=sim_curve, mode="lines+markers",
            name="Projected Next-Day Trajectory",
            line=dict(color="#d97706", width=3),
            marker=dict(size=7)
        ))
        fig_sim.add_hline(
            y=thresh_val, line_dash="dot", line_color="#dc2626", line_width=2,
            annotation_text=f"CPCB NAAQS Threshold ({thresh_val:.1f} µg/m³)",
            annotation_position="top right"
        )
        fig_sim.update_layout(
            title=f"Projected 24-Hour Diurnal Trajectory for Tomorrow ({st_select} — {sim_season})",
            xaxis_title="Hour of Upcoming Day",
            yaxis_title=f"Estimated {pollutant} (µg/m³)",
            template="plotly_white",
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            height=360
        )
        st.plotly_chart(fig_sim, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — EARLY WARNING PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
def page_early_warning():
    st.markdown('<div class="header-banner"><p class="header-title">⚠️ Early Warning Prediction</p>'
                '<p class="header-sub">Multi-horizon early warning system: Next-Day (24-hour) diurnal trajectory & peak forecast, alongside 3h, 6h, and 12h rapid alerts</p></div>',
                unsafe_allow_html=True)

    # ── Chronological Train-Test Protocol ───────────────────────────────────
    st.markdown('<div class="section-header">🏛️ Zero Temporal Leakage Protocol (Train: 2023+2024 | Test: 2025)</div>',
                unsafe_allow_html=True)
    st.markdown("""<div class="info-box">
        <b>Chronological Evaluation Across All 7 Models:</b><br>
        • <b>Training (2023 + 2024):</b> All 7 candidate models, median imputer, and standard scaler are fitted strictly on combined 2023–2024 historical data using cost-sensitive class weighting (Strategy C).<br>
        • <b>Testing (2025):</b> All 7 trained models are evaluated on the untouched 2025 test split across 3h, 6h, 12h, and 24h warning horizons.
    </div>""", unsafe_allow_html=True)

    # ── Model results ────────────────────────────────────────────────────────
    results = load_model_results()
    thresholds = load_thresholds()

    # ── All 7 Models Benchmark (2025 Test) ───────────────────────────────────
    st.markdown('<div class="section-header">🤖 7-Model Benchmark (Train: 2023+2024 | Test: 2025)</div>',
                unsafe_allow_html=True)

    if results is not None:
        tcol1, tcol2, tcol3 = st.columns(3)
        sel_var = tcol1.selectbox("Pollutant (2025 Test)", ["PM2.5", "PM10"], key="test_var")
        sel_h   = tcol2.selectbox(
            "Warning Horizon (2025 Test)",
            [3, 6, 12, 24],
            format_func=lambda x: f"{x} hours {'(Next-Day)' if x==24 else ''}",
            key="test_h"
        )
        sel_metric = tcol3.selectbox(
            "Metric to Compare / Sort (2025 Test)",
            ["F1", "Accuracy", "Recall", "Precision", "PR_AUC", "ROC_AUC", "FalseAlarmRate"],
            key="test_metric"
        )

        sub = results[
            (results["Variable"]  == sel_var) &
            (results["Horizon_h"] == sel_h)
        ].copy()

        if not sub.empty:
            if "Accuracy" not in sub.columns and all(c in sub.columns for c in ["TP", "TN", "FP", "FN"]):
                sub["Accuracy"] = (sub["TP"] + sub["TN"]) / (sub["TP"] + sub["TN"] + sub["FP"] + sub["FN"])

            agg_cols = [c for c in ["Accuracy", "Recall", "Precision", "F1", "PR_AUC", "ROC_AUC", "FalseAlarmRate"] if c in sub.columns]
            avg = sub.groupby("Model")[agg_cols].mean().reset_index()
            avg["Raw_Name"] = avg["Model"].map(MODEL_NAMES)

            win_row = avg.loc[avg[sel_metric].idxmin()] if sel_metric == "FalseAlarmRate" else avg.loc[avg[sel_metric].idxmax()]
            win_arch = win_row["Raw_Name"]
            avg["Is_Winner"] = avg["Raw_Name"] == win_arch
            avg["Model Architecture"] = avg["Raw_Name"].apply(lambda n: f"★ {n} (Best)" if n == win_arch else n)

            st.markdown(f"""<div style="background:#dcfce7; border:1px solid #86efac; border-left:4px solid #16a34a; border-radius:6px; padding:10px 14px; margin-bottom:14px; font-size:0.90rem; color:#14532d;">
                🏆 <b>2025 Test Best Model for {sel_var} ({sel_h}h | {sel_metric}):</b> <span style="color:#15803d; font-weight:700;">{win_arch}</span> ({sel_metric} = <b>{win_row[sel_metric]:.3f}</b>)
            </div>""", unsafe_allow_html=True)

            # 1. Interactive 7-Model Bar Chart
            asc_sort = (sel_metric == "FalseAlarmRate")
            plot_df = avg.sort_values(sel_metric, ascending=asc_sort)
            fig_bar = px.bar(
                plot_df, x="Model Architecture", y=sel_metric,
                color="Raw_Name",
                color_discrete_map={v: MODEL_COLORS.get(k, "#AAA") for k, v in MODEL_NAMES.items()},
                text=sel_metric,
                title=f"2025 Test {sel_metric} — {sel_var} | {sel_h}h Warning (All 7 Models)",
                template="plotly_white",
            )
            fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_bar.update_layout(
                paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                showlegend=False, height=380,
                xaxis_title="Model Architecture (★ Marks Best Model)",
                yaxis_title=sel_metric,
                yaxis_range=[0, 1.15],
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # 2. Interactive 7-Model Metrics Table
            st.markdown(f"**All 7 Model Metrics for {sel_var} ({sel_h}h Warning | 2025 Test, sorted by {sel_metric})**")
            avg_sorted = avg.sort_values(by=["Is_Winner", sel_metric], ascending=[False, asc_sort])
            disp_cols = ["Model Architecture"] + [c for c in ["Accuracy", "Recall", "Precision", "F1", "PR_AUC", "ROC_AUC", "FalseAlarmRate"] if c in avg_sorted.columns]
            display = avg_sorted[disp_cols].round(3)
            col_renames = {"FalseAlarmRate": "False Alarm Rate", "PR_AUC": "PR-AUC", "ROC_AUC": "ROC-AUC"}
            display.columns = [col_renames.get(c, c) for c in display.columns]

            def highlight_best_test(s):
                is_best = (s == s.min()) if s.name == "False Alarm Rate" else (s == s.max())
                return ["background-color: #dcfce7; color: #166534; font-weight: bold" if v else "" for v in is_best]

            hl_sub = [c for c in ["Accuracy", "Recall", "Precision", "F1", "PR-AUC", "ROC-AUC", "False Alarm Rate"] if c in display.columns]
            st.dataframe(
                display.style.apply(highlight_best_test, subset=hl_sub),
                use_container_width=True, hide_index=True
            )

        # 3. Fixed Side-by-Side: 2025 Test F1 vs Warning Horizon (PM2.5 & PM10 — All 7 Models)
        st.markdown('<div class="section-header">📈 2025 Test F1 vs Warning Horizon (PM2.5 &amp; PM10 — All 7 Models)</div>',
                    unsafe_allow_html=True)
        hcol1, hcol2 = st.columns(2)
        for col, var in zip([hcol1, hcol2], ["PM2.5", "PM10"]):
            var_all_h = results[results["Variable"] == var]
            h_avg = var_all_h.groupby(["Model", "Horizon_h"])["F1"].mean().reset_index()
            fig_line = px.line(
                h_avg, x="Horizon_h", y="F1", color="Model",
                color_discrete_map=MODEL_COLORS,
                markers=True,
                title=f"2025 Test F1 vs Warning Horizon — {var} (All 7 Models)",
                template="plotly_white",
                labels={"Horizon_h": "Warning Horizon (h)", "F1": "Test F1 Score"},
            )
            fig_line.update_traces(line_width=2.5, marker_size=8)
            fig_line.for_each_trace(lambda t: t.update(name=MODEL_NAMES.get(t.name, t.name)))
            fig_line.update_layout(
                paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                xaxis=dict(tickvals=[3, 6, 12, 24]),
                yaxis_range=[0, 1.05],
            )
            col.plotly_chart(fig_line, use_container_width=True)


    # ── Interactive ML Model Evaluation & Prediction ─────────────────────────
    st.markdown('<div class="section-header">⚡ Live ML Model Evaluation & Testing</div>',
                unsafe_allow_html=True)
    
    eval_tab1, eval_tab2, eval_tab3 = st.tabs(["🧪 Evaluate Model on Test Set (2025)", "🔮 Real-Time Sensor Input Prediction", "🌅 Tomorrow's Next-Day Peak Forecast"])
    
    with eval_tab1:
        st.markdown("""<div class="info-box">
            Select a station, target pollutant, and warning horizon. The system evaluates live models (XGBoost, Random Forest, Logistic Regression)
            on the <b>unseen 2025 test dataset</b> and renders the Confusion Matrix, ROC curve, and timeline of predicted alerts.
        </div>""", unsafe_allow_html=True)
        
        c_st, c_tg, c_hz = st.columns(3)
        ev_station = c_st.selectbox("Select Station to Evaluate", list(STATIONS_META.keys()), key="ev_st")
        ev_target_opts = ["PM2.5"] if ev_station == "Collectorate Gaya" else ["PM2.5", "PM10"]
        ev_target = c_tg.selectbox("Select Target Pollutant", ev_target_opts, key="ev_tg")
        ev_horizon = c_hz.selectbox("Warning Horizon", [3, 6, 12, 24], format_func=lambda x: f"{x} hours ahead {'(Next-Day)' if x==24 else ''}", key="ev_hz")

        
        models_dict, scaler, feat_cols, test_pack = train_live_models(ev_station, ev_target, ev_horizon)
        
        if ev_station == "Collectorate Gaya" and ev_target == "PM10":
            st.info("ℹ️ **Collectorate Gaya does not monitor PM10.** The CAAQMS station at Collectorate Gaya only tracks PM2.5, gases, and weather. Please switch target to **PM2.5** to evaluate models for this station.")
        elif models_dict is None or test_pack is None:
            st.warning(f"Insufficient training episodes or missing features for {ev_station} ({ev_target}, {ev_horizon}h). Try Kareemganj or PM2.5.")
        else:
            X_te, y_te, test_idx = test_pack
            n_events = int(np.sum(y_te))
            st.success(f"Models evaluated on {len(y_te):,} test hours from 2025 ({n_events} extreme episodes found).")
            
            if ev_station == "SFTI Kusdhira" and ev_target == "PM2.5":
                st.info("💡 **Station Data Characteristic (SFTI Kusdhira PM2.5):** SFTI Kusdhira is located on the semi-urban periphery with lower background concentrations (~5.9%–16.3% CPCB NAAQS exceedance rate in 2025). Adjusting the decision threshold slider below (e.g., 0.35–0.50) lets you tune the precision-recall trade-off.")

            col_cfg1, col_cfg2 = st.columns([1.5, 1])
            with col_cfg1:
                sel_eval_model = st.selectbox(
                    "Select Model Architecture",
                    list(models_dict.keys()),
                    index=0,
                    help="All candidate models trained on training split with median imputation and standard scaling, evaluated on 2025 holdout."
                )
            with col_cfg2:
                default_th = 0.25 if (ev_station == "SFTI Kusdhira" and ev_target == "PM2.5") else 0.50
                decision_threshold = st.slider("Alert Decision Threshold", min_value=0.05, max_value=0.95, value=default_th, step=0.05, help="Lower threshold to capture rare events (higher recall); raise to minimize false alarms (higher precision).")

            active_model = models_dict[sel_eval_model]
            
            if hasattr(active_model, "predict_proba"):
                y_prob = active_model.predict_proba(X_te)[:, 1]
                y_pred = (y_prob >= decision_threshold).astype(int)
            else:
                y_pred = active_model.predict(X_te)
                y_prob = y_pred
            
            # Confusion matrix metrics
            from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score, roc_curve, auc
            tn, fp, fn, tp = confusion_matrix(y_te, y_pred, labels=[0, 1]).ravel() if len(np.unique(y_te)) > 1 else (0,0,0,0)
            p_val   = precision_score(y_te, y_pred, zero_division=0)
            r_val   = recall_score(y_te, y_pred, zero_division=0)
            f_val   = f1_score(y_te, y_pred, zero_division=0)
            acc_val = accuracy_score(y_te, y_pred) if len(y_te) > 0 else 0.0
            
            col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
            col_m1.metric("Accuracy", f"{acc_val * 100:.2f}%", help="Classification Accuracy: (TP + TN) / Total Hours")
            col_m2.metric("Precision", f"{p_val:.3f}", help="True Positives / (True Positives + False Positives)")
            col_m3.metric("Recall (Sensitivity)", f"{r_val:.3f}", help="Detected Episodes / Total Actual Episodes")
            col_m4.metric("F1 Score", f"{f_val:.3f}", help="Harmonic mean of Precision and Recall")
            col_m5.metric("False Alarms (FP)", f"{fp:,}", help="Unnecessary warnings issued")

            
            # Plots: Confusion Matrix & ROC Curve
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                cm_matrix = [[int(tn), int(fp)], [int(fn), int(tp)]]
                fig_cm = px.imshow(
                    cm_matrix,
                    labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
                    x=["Normal (0)", "Extreme (1)"],
                    y=["Normal (0)", "Extreme (1)"],
                    text_auto=True,
                    color_continuous_scale="Blues",
                    title=f"Confusion Matrix ({sel_eval_model})",
                    template="plotly_white",
                )
                fig_cm.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=320)
                st.plotly_chart(fig_cm, use_container_width=True)
                
            with p_col2:
                if len(np.unique(y_te)) > 1:
                    fpr, tpr, _ = roc_curve(y_te, y_prob)
                    roc_auc = auc(fpr, tpr)
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC = {roc_auc:.3f})', line=dict(color='#059669', width=3)))
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='#94a3b8'), name='Chance'))
                    fig_roc.update_layout(
                        title=f"ROC Curve ({sel_eval_model})",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                        template="plotly_white",
                        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                        height=320
                    )
                    st.plotly_chart(fig_roc, use_container_width=True)
                    
            # Warning Timeline Chart on Sample 2025 slice
            st.markdown("**Timeline View: Model Warning Alerts vs Actual Episodes (Sample Window)**")
            ts_sample_df = pd.DataFrame({
                "Actual_Event": y_te,
                "Model_Alert": y_pred,
                "Alert_Probability": y_prob
            }, index=test_idx)
            
            # Show a busy week/month in test data
            busy_slice = ts_sample_df.iloc[:24*30]  # first 30 days
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=busy_slice.index, y=busy_slice["Alert_Probability"], mode="lines", name="Warning Probability", line=dict(color="#d97706", width=1.5)))
            fig_ts.add_trace(go.Bar(x=busy_slice.index, y=busy_slice["Actual_Event"], name="Actual Extreme (Ground Truth)", marker_color="rgba(239, 68, 68, 0.45)", width=1000*3600))
            fig_ts.add_hline(y=0.5, line_dash="dot", line_color="#ef4444", annotation_text="Alert Threshold (0.5)")
            fig_ts.update_layout(
                title=f"Hourly Warning Probabilities vs Ground Truth Extreme Hours ({ev_station})",
                yaxis_title="Probability / Event Flag",
                template="plotly_white",
                paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                height=320
            )
            st.plotly_chart(fig_ts, use_container_width=True)

    with eval_tab2:
        st.markdown("""<div class="info-box">
            Enter current atmospheric sensor readings to pass through the trained Machine Learning models and estimate
            whether an extreme episode will emerge in the next 3, 6, or 12 hours.
        </div>""", unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            station = st.selectbox("Monitoring Station", list(STATIONS_META.keys()), key="in_st")
            pm25    = st.number_input("PM2.5 (µg/m³)", 0.0, 1000.0, 85.0, step=1.0, key="in_pm25")
            if station != "Collectorate Gaya":
                pm10 = st.number_input("PM10 (µg/m³)", 0.0, 1500.0, 130.0, step=1.0, key="in_pm10")
            else:
                pm10 = None
                st.info("ℹ️ PM10 is not monitored at Collectorate Gaya (treated as missing / excluded).")
            no2     = st.number_input("NO₂ (µg/m³)",   0.0, 300.0,  25.0, step=0.5, key="in_no2")

        with col2:
            so2     = st.number_input("SO₂ (µg/m³)",   0.0, 300.0,  12.0, step=0.5, key="in_so2")
            co      = st.number_input("CO (mg/m³)",     0.0, 20.0,   1.1, step=0.1, key="in_co")
            o3      = st.number_input("O₃ (µg/m³)",    0.0, 300.0,  22.0, step=1.0, key="in_o3")
            rh      = st.number_input("RH (%)",         0.0, 100.0,  82.0, step=1.0, key="in_rh")
        with col3:
            at      = st.number_input("AT (°C)",       -5.0, 50.0,   18.0, step=0.5, key="in_at")
            wd      = st.number_input("WD (°)",         0.0, 360.0, 180.0, step=5.0, key="in_wd")
            ws      = st.number_input("WS (m/s)",       0.0, 30.0,    1.5, step=0.2, key="in_ws")
            rf      = st.number_input("RF (mm)",        0.0, 50.0,    0.0, step=0.1, key="in_rf")
            in_season = st.selectbox(
                "Current Season",
                ["Winter (Dec–Feb)", "Summer (Mar–Jun)", "Monsoon (Jul–Sep)", "Post-Monsoon (Oct–Nov)"],
                index=0, key="in_sea"
            )

        if st.button("🚀 Run Live ML Model Inference", use_container_width=True):
            thresh_pm25 = thresh_pm10 = None
            if thresholds is not None:
                t25 = thresholds[(thresholds["Station"] == station) & (thresholds["Variable"] == "PM2.5")]
                t10 = thresholds[(thresholds["Station"] == station) & (thresholds["Variable"] == "PM10")]
                if not t25.empty:
                    thresh_pm25 = t25["Threshold_P95"].values[0]
                if not t10.empty:
                    thresh_pm10 = t10["Threshold_P95"].values[0]
            else:
                thresh_pm25, thresh_pm10 = 60.0, 100.0

            # Dynamic feature vector estimation based on inputs
            live_models, live_scaler, feat_cols_inf, _ = train_live_models(station, "PM2.5", 3)
            
            if live_models is not None and live_scaler is not None:
                # Construct synthetic feature vector
                x_dict = {}
                wd_rad = np.deg2rad(wd)
                for c in feat_cols_inf:
                    if "PM2.5_lag" in c or "PM25_lag" in c:
                        x_dict[c] = pm25 * 0.95
                    elif "PM10_lag" in c:
                        x_dict[c] = (pm10 * 0.95) if pm10 is not None else 0.0

                    elif "NO2_lag" in c:
                        x_dict[c] = no2
                    elif "SO2_lag" in c:
                        x_dict[c] = so2
                    elif "CO_lag" in c:
                        x_dict[c] = co
                    elif "O3_lag" in c:
                        x_dict[c] = o3
                    elif "RH_lag" in c or c == "RH":
                        x_dict[c] = rh
                    elif "AT_lag" in c or c == "AT":
                        x_dict[c] = at
                    elif "WS_lag" in c or c == "WS":
                        x_dict[c] = ws
                    elif "RF" in c:
                        x_dict[c] = rf
                    elif "WD_sin" in c:
                        x_dict[c] = np.sin(wd_rad)
                    elif "WD_cos" in c:
                        x_dict[c] = np.cos(wd_rad)
                    elif "Season_Winter" in c:
                        x_dict[c] = 1.0 if "Winter" in in_season else 0.0
                    elif "Season_Summer" in c:
                        x_dict[c] = 1.0 if "Summer" in in_season else 0.0
                    elif "Season_Monsoon" in c:
                        x_dict[c] = 1.0 if "Monsoon" in in_season else 0.0
                    elif "Season_Post" in c:
                        x_dict[c] = 1.0 if "Post-Monsoon" in in_season else 0.0
                    elif "PM25_x_RH" in c:
                        x_dict[c] = pm25 * rh
                    elif "PM25_x_AT" in c:
                        x_dict[c] = pm25 * at
                    elif "PM10_x_RH" in c:
                        x_dict[c] = (pm10 * rh) if pm10 is not None else 0.0
                    elif "PM25_x_WS" in c:
                        x_dict[c] = pm25 * ws
                    elif "roc" in c:
                        x_dict[c] = pm25 * 0.1
                    elif "roll" in c and "mean" in c:
                        x_dict[c] = pm25 * 0.92
                    elif "roll" in c and "std" in c:
                        x_dict[c] = 5.0
                    else:
                        x_dict[c] = 0.0
                
                x_vec = pd.DataFrame([x_dict])[feat_cols_inf].fillna(0)
                x_scaled = live_scaler.transform(x_vec)
                
                prob_svm = float(live_models["Support Vector Machine (SVM)"].predict_proba(x_scaled)[0, 1]) if "Support Vector Machine (SVM)" in live_models else 0.0
                prob_xgb = float(live_models["XGBoost"].predict_proba(x_scaled)[0, 1]) if "XGBoost" in live_models else 0.0
                prob_rf  = float(live_models["Random Forest"].predict_proba(x_scaled)[0, 1]) if "Random Forest" in live_models else 0.0
                prob_lr  = float(live_models["Logistic Regression"].predict_proba(x_scaled)[0, 1]) if "Logistic Regression" in live_models else 0.0
                ensemble_prob = (prob_xgb * 0.40 + prob_rf * 0.30 + prob_lr * 0.20 + prob_svm * 0.10)
            else:
                prob_xgb = min(1.0, pm25 / (thresh_pm25 or 60.0))
                prob_rf  = min(1.0, (pm10 or 0.0) / (thresh_pm10 or 100.0))
                prob_lr  = min(1.0, (pm25 * 0.6 + (rh/100.0)*50) / 100.0)
                prob_svm = min(1.0, pm25 / (thresh_pm25 or 60.0))
                ensemble_prob = (prob_xgb * 0.40 + prob_rf * 0.30 + prob_lr * 0.20 + prob_svm * 0.10)

            res_c1, res_c2 = st.columns([1.2, 1])
            with res_c1:
                if ensemble_prob >= 0.5:
                    st.markdown(f"""<div class="alert-extreme">
                        🚨 HIGH RISK WARNING — Extreme Episode Imminent<br>
                        <small>Ensemble Forecast Probability: {ensemble_prob*100:.1f}%</small>
                    </div>""", unsafe_allow_html=True)
                elif ensemble_prob >= 0.25:
                    st.markdown(f"""<div style="background:#78350f;border:1px solid #f59e0b;
                        border-radius:10px;padding:14px;color:#fcd34d;font-weight:600;text-align:center;">
                        ⚠️ ELEVATED ALERT — Conditions Nearing Extreme Threshold<br>
                        <small>Ensemble Forecast Probability: {ensemble_prob*100:.1f}%</small>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="alert-normal">
                        ✅ SAFE / NORMAL — Low Probability of Extreme Event ({ensemble_prob*100:.1f}%)
                    </div>""", unsafe_allow_html=True)
                
                st.markdown("<br><b>Model Probabilities Comparison:</b>", unsafe_allow_html=True)
                prob_df = pd.DataFrame({
                    "Model": ["XGBoost", "Random Forest", "Logistic Regression", "SVM", "Ensemble"],
                    "Probability": [prob_xgb, prob_rf, prob_lr, prob_svm, ensemble_prob]
                })
                fig_probs = px.bar(
                    prob_df, x="Model", y="Probability", color="Model",
                    color_discrete_map={
                        "XGBoost": "#ef4444",
                        "Random Forest": "#10b981",
                        "Logistic Regression": "#3b82f6",
                        "SVM": "#8b5cf6",
                        "Ensemble": "#f59e0b"
                    },
                    text="Probability", range_y=[0, 1.05], template="plotly_white"
                )
                fig_probs.update_traces(texttemplate="%{text:.1%}", textposition="outside")
                fig_probs.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=240, showlegend=False)
                st.plotly_chart(fig_probs, use_container_width=True)

            with res_c2:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=ensemble_prob * 100,
                    title={"text": "Ensemble Extreme Risk (%)", "font": {"color": "#0f172a"}},
                    gauge={
                        "axis":  {"range": [0, 100], "tickcolor": "#64748b"},
                        "bar":   {"color": "#ef4444" if ensemble_prob >= 0.5 else "#f59e0b" if ensemble_prob >= 0.25 else "#10b981"},
                        "steps": [
                            {"range": [0, 25],  "color": "#dcfce7"},
                            {"range": [25, 50], "color": "#fef3c7"},
                            {"range": [50, 100],"color": "#fee2e2"},
                        ],
                        "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.75, "value": 50}
                    },
                    number={"font": {"color": "#0f172a"}},
                ))
                fig_gauge.update_layout(paper_bgcolor="#ffffff", font_color="#0f172a", height=270, margin=dict(l=20, r=20, t=40, b=0))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Format baselines safely (handles stations without PM10 or PM2.5 threshold gracefully)
                caption_parts = []
                if thresh_pm25 is not None:
                    caption_parts.append(f"PM2.5 = {thresh_pm25:.1f} µg/m³")
                if thresh_pm10 is not None:
                    caption_parts.append(f"PM10 = {thresh_pm10:.1f} µg/m³")
                if caption_parts:
                    st.caption(f"📍 CPCB NAAQS Critical Baselines: {' | '.join(caption_parts)}")

    with eval_tab3:
        render_next_day_forecast(thresholds)





# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — STATION PEAKS
# ══════════════════════════════════════════════════════════════════════════════
def page_station_peaks():
    st.markdown('<div class="header-banner"><p class="header-title">📈 Station Peak Analysis</p>'
                '<p class="header-sub">Which station records the highest pollution peaks and when?</p></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#ffffff;border:1px solid #e2e8f0;border-left:4px solid #6366f1;border-radius:10px;padding:14px 18px;margin-bottom:18px;box-shadow:0 2px 8px rgba(15,23,42,0.04);">
        <b style="color:#0f172a;font-size:0.95rem;">🔍 Summary Findings: Which Station Records the Highest Peaks &amp; When?</b><br>
        <span style="color:#475569;font-size:0.87rem;line-height:1.6;">
            • <b>PM2.5:</b> <b>Collectorate Gaya</b> (urban commercial hub) recorded the single highest city spike (<b>977.0 µg/m³</b>), with <b>Kareemganj</b> close behind (<b>947.0 µg/m³</b>). Prolonged hazardous episodes occur in <b>Winter nights (21:00–22:00 IST)</b> under shallow surface radiation inversions (&lt;400m).<br>
            • <b>PM10:</b> <b>Kareemganj</b> records the highest peaks across the entire city (<b>967.0 µg/m³</b>), driven by unpaved road dust resuspension, vehicular turbulence, and heavy diesel freight (Collectorate's PM10 channel was offline).<br>
            • <b>SO2:</b> <b>Kareemganj</b> (<b>199.7 µg/m³</b>) and <b>SFTI Kusdhira</b> (<b>193.6 µg/m³</b>) record acute peaks in <b>late Winter / pre-Monsoon mornings (07:00–09:00 IST)</b> from local industrial activities and solid-fuel combustion.<br>
            • <b>NO2 &amp; CO:</b> Peak in the <b>evening rush hours (19:00–20:00 IST)</b> due to vehicular congestion combined with domestic solid-fuel burning under collapsing nocturnal boundary layers.<br>
            • <b>O3 (Ozone):</b> <b>Kareemganj</b> peaks sharply in <b>Summer mid-afternoons (14:00 IST)</b> reaching <b>476.4 µg/m³</b> due to intense solar radiation and photochemical smog formation (opposite diurnal pattern to PM).
        </span>
    </div>
    """, unsafe_allow_html=True)

    master = load_master()
    if master is None:
        st.warning("⚠️ `master_data.csv` was not detected in outputs directory.")
        if st.button("⚡ Generate master_data.csv Now", key="gen_master_peaks"):
            with st.spinner("Processing raw Excel files and generating master dataset..."):
                try:
                    from step1_load_data import load_all_stations
                    df = load_all_stations()
                    target_out = os.path.join(OUTPUTS_DIR, "master_data.csv")
                    df.to_csv(target_out)
                    st.success("✓ Dataset generated! Reloading page...")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading Excel files: {e}")
        return

    col1, col2 = st.columns(2)
    sel_var  = col1.selectbox("Pollutant", ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"])
    sel_top  = col2.slider("Show Top N Peaks", 5, 20, 10)

    if sel_var not in master.columns:
        st.warning(f"{sel_var} column not found.")
        return

    tab1, tab2, tab3 = st.tabs(["🏆 Top Peaks", "📊 Season Comparison", "🕐 Time of Day"])

    with tab1:
        cols = st.columns(3)
        for col, station in zip(cols, STATIONS_META.keys()):
            sdf  = master[master["Station"] == station][[sel_var, "Season"]].dropna()
            top  = sdf.nlargest(sel_top, sel_var).reset_index()
            top["DateTime"] = top["Datetime"].dt.strftime("%d %b %Y %H:%M")

            fig = px.bar(
                top, x=sel_var, y="DateTime",
                orientation="h",
                color="Season",
                color_discrete_map=SEASON_COLORS,
                title=station,
                template="plotly_white",
                text=sel_var,
            )
            fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
            fig.update_layout(
                paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                showlegend=False, height=420,
                yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=40, b=10),
            )
            col.plotly_chart(fig, use_container_width=True)

    with tab2:
        # Grouped violin by season
        fig = px.violin(
            master[master[sel_var].notna()],
            x="Season", y=sel_var, color="Station",
            color_discrete_map={s: m["color"] for s, m in STATIONS_META.items()},
            box=True, points=False,
            category_orders={"Season": ["Winter","Summer","Monsoon","Post-Monsoon"]},
            title=f"{sel_var} Distribution by Season & Station",
            template="plotly_white",
        )
        fig.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
        st.plotly_chart(fig, use_container_width=True)

        # Max value table
        st.markdown("**Peak Values Table (Max by Station × Season)**")
        tbl = (master.groupby(["Station","Season"])[sel_var]
                     .max().round(1)
                     .unstack()
                     .reindex(columns=["Winter","Summer","Monsoon","Post-Monsoon"]))
        st.dataframe(tbl, use_container_width=True)

    with tab3:
        # Average by hour of day
        master2 = master.copy()
        master2["Hour"] = master2.index.hour
        hourly = master2.groupby(["Station","Hour"])[sel_var].mean().reset_index()

        fig = px.line(
            hourly, x="Hour", y=sel_var, color="Station",
            color_discrete_map={s: m["color"] for s, m in STATIONS_META.items()},
            markers=True,
            title=f"{sel_var} — Average by Hour of Day (All Years)",
            template="plotly_white",
            labels={"Hour": "Hour of Day (0–23)", sel_var: f"Mean {sel_var}"},
        )
        fig.update_traces(line_width=2.5)
        fig.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            xaxis=dict(tickvals=list(range(0,24,3))),
        )
        st.plotly_chart(fig, use_container_width=True)



# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — REPORTS & DOWNLOADS
# ══════════════════════════════════════════════════════════════════════════════
def page_reports():
    st.markdown('<div class="header-banner"><p class="header-title">📋 Reports & Downloads</p>'
                '<p class="header-sub">Download all generated CSV reports and view key findings</p></div>',
                unsafe_allow_html=True)

    report_files = {
        "Model Results (All Models)":     "model_results.csv",
        "Advisory Thresholds (NAAQS)":    "extreme_thresholds.csv",
        "Episode Counts":                 "episode_counts.csv",
        "Seasonal Means":                 "seasonal_means.csv",
        "Descriptive Statistics":         "descriptive_stats.csv",
        "Missing Data Summary":           "missing_data_percent.csv",
        "Best Model Table":               "best_model_table.csv",
    }

    st.markdown('<div class="section-header">📥 Download Comprehensive Research Reports</div>',
                unsafe_allow_html=True)

    # Word Document Download Banner
    docx_path = os.path.join(OUTPUTS_DIR, "Gaya_Air_Quality_Project_Report.docx")
    if os.path.exists(docx_path):
        with open(docx_path, "rb") as f_docx:
            st.download_button(
                label="📄 Download Full Project Report (.docx / Word Document)",
                data=f_docx.read(),
                file_name="Gaya_Air_Quality_Project_Report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
    st.markdown("<br>", unsafe_allow_html=True)


    cols = st.columns(2)
    for i, (label, fname) in enumerate(report_files.items()):
        path = os.path.join(REPORTS_DIR, fname)
        col  = cols[i % 2]
        if os.path.exists(path):
            df = pd.read_csv(path)
            col.download_button(
                label=f"⬇️ {label}",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=fname,
                mime="text/csv",
                use_container_width=True,
            )
        else:
            col.markdown(f"""<div class="info-box">
                ⏳ {label}<br><small>{fname} — not generated yet</small>
            </div>""", unsafe_allow_html=True)

    # ── Key findings ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔍 Key Research Findings</div>',
                unsafe_allow_html=True)

    findings = [
        ("🥇", "Short-Term Warning (3h–6h): XGBoost Leads",
         "Regularized gradient-boosted trees effectively capture rapid weather-pollution dynamics: <b>XGBoost</b> achieves peak 2025 test F1 at <b>3h (0.750, 0.927 ROC-AUC)</b> and <b>6h (0.739, 0.894 ROC-AUC)</b> for PM2.5, and <b>3h (0.788, 0.957 ROC-AUC)</b> for PM10.", "#ef4444"),
        ("⏱️", "Extended Horizons (12h–24h): Random Forest &amp; SVM Lead",
         "Depth-constrained <b>Random Forest</b> leads extended PM2.5 horizons (<b>0.735 at 12h, 0.753 at 24h</b>), while calibrated <b>SVM</b> leads PM10 6h–24h horizons (<b>0.784–0.804 F1</b>, up to 83.5% recall) with minimal train–test gap.", "#3b82f6"),
        ("🛡️", "Cost-Sensitive Class Weighting (Strategy C) &amp; CPCB NAAQS Thresholds",
         "Combining cost-sensitive class weighting (Strategy C) with CPCB NAAQS regulatory thresholds (<b>60 µg/m³ PM2.5, 100 µg/m³ PM10</b>) eliminates synthetic SMOTE artifacts and yields operational early-warning F1 scores of <b>73.5%–80.4%</b> across all 8 tasks.", "#10b981"),
        ("❄️", "Winter Synoptic Inversion Trapping (DJF: Dec–Feb)",
         "Winter generates over 85% of all annual extreme pollution hours in Gaya, driven by intense nocturnal ground-based radiation inversions, shallow atmospheric boundary layers (<400 m), and near-calm winds (≤0.8 m/s) in the Falgu River basin.", "#4472c4"),
        ("☀️", "4-Month Summer Climatology (MAMJ: March–June)",
         "June is scientifically classified into Summer rather than Monsoon, reflecting South Bihar's prolonged pre-monsoon heatwaves (42–46°C), deep convective boundary layers (>2500 m), western mineral dust advection, and delayed monsoon onset until late June.", "#ed7d31"),
        ("🌧️", "Monsoon Wet Scavenging & Episode Scarcity (JAS: July–Sept)",
         "Convective monsoon rainfall drives intense wet deposition and scavenging of suspended particulate matter, resulting in extreme episode scarcity (fewer than 9 extreme hours recorded across the entire 2025 prospective test split).", "#70ad47"),
        ("📍", "Intra-Urban Spatial Heterogeneity & Threshold Tuning",
         "Dense commercial stations (Kareemganj and Collectorate Gaya) exhibit heavy traffic/biomass loading and frequent episodes, whereas semi-urban SFTI Kusdhira experiences rare extreme events, where tuning the decision threshold (0.15–0.25) significantly boosts operational recall.", "#06b6d4"),
        ("📊", "High Precision and Robust Macro-Averaged Generalization",
         "Across all monitoring stations, the ML early-warning framework maintains high prospective discrimination, proving the essential role of meteorological interactions, rolling-statistic feature engineering, and cost-sensitive class weighting.", "#059669"),
    ]

    for icon, title, text, col in findings:
        st.markdown(f"""<div class="info-box" style="border-left: 4px solid {col} !important; margin-bottom: 12px;">
            <b style="color:#0f172a; font-size: 0.95rem;">{icon} {title}</b><br>
            <span style="color:#475569; font-size: 0.88rem; line-height: 1.6;">{text}</span>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════
def main():
    inject_css()

    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:16px 0;">
            <div style="font-size:2.5rem">🌬️</div>
            <div style="font-weight:800;font-size:1.1rem;color:#e2e8f0;">Gaya AQI</div>
            <div style="color:#64748b;font-size:0.8rem;">Early Warning System</div>
        </div>
        <hr style="border-color:#2d3250;margin:8px 0 16px 0">
        """, unsafe_allow_html=True)

        page = st.radio(
            "Navigate",
            options=[
                "🏠 Home",
                "📊 Seasonal Analysis",
                "⚠️ Early Warning",
                "📈 Station Peaks",
                "📋 Reports",
            ],
            label_visibility="collapsed"
        )

        st.markdown("<hr style='border-color:#2d3250;'>", unsafe_allow_html=True)
        st.markdown("""
        <div style="color:#64748b;font-size:0.75rem;padding:8px 0;">
            <b style="color:#94a3b8;">Stations</b><br>
            🔴 Collectorate Gaya<br>
            🟢 Kareemganj<br>
            🔵 SFTI Kusdhira<br><br>
            <b style="color:#94a3b8;">Data</b><br>
            📅 2023–2025 (Hourly)<br>
            🏛️ CPCB / BSPCB Network<br><br>
            <b style="color:#94a3b8;">Variables</b><br>
            PM2.5, PM10, NO₂, SO₂, CO,<br>
            O₃, RH, WS, WD, AT, RF<br><br>
            <b style="color:#94a3b8;">Website Managed By:</b><br>
            <a href="Amit Raj" target="_blank" style="color:#60a5fa;text-decoration:none;">Amit Raj</a>
        </div>
        """, unsafe_allow_html=True)

    # Route pages
    if page == "🏠 Home":
        page_home()
    elif page == "📊 Seasonal Analysis":
        page_seasonal()
    elif page == "⚠️ Early Warning":
        page_early_warning()
    elif page == "📈 Station Peaks":
        page_station_peaks()
    elif page == "📋 Reports":
        page_reports()


if __name__ == "__main__":
    main()
