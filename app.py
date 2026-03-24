"""
Stock Price Prediction Dashboard
=================================
Streamlit app — LSTM model powered predictions
NSE/BSE stocks via yfinance | stock_master_full.xlsx search
"""

import os
import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
import joblib
import tensorflow as tf

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ─── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR        = Path("models")
STOCK_MASTER_FILE = "stock_master_full.xlsx"
SEQ_LENGTH        = 60
START_DATE        = "2020-12-01"

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Syne', sans-serif;
    }
    .stApp {
        background: #0a0e1a;
        color: #e8eaf0;
    }
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0d1220;
        border-right: 1px solid #1e2d4a;
    }
    section[data-testid="stSidebar"] * {
        color: #c8cfe0 !important;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #1a2540 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.8rem;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 3px; height: 100%;
        background: #00d4ff;
        border-radius: 3px 0 0 3px;
    }
    .metric-card.green::before  { background: #00e676; }
    .metric-card.red::before    { background: #ff4444; }
    .metric-card.yellow::before { background: #ffd600; }

    .metric-label {
        font-size: 0.72rem;
        color: #6b7a99;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.6rem;
        font-weight: 600;
        color: #e8eaf0;
        line-height: 1.1;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #8892aa;
        margin-top: 0.2rem;
    }

    /* Company header */
    .company-header {
        background: linear-gradient(135deg, #0f1e35 0%, #162b4a 100%);
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .company-name {
        font-size: 1.5rem;
        font-weight: 800;
        color: #e8eaf0;
        letter-spacing: -0.3px;
    }
    .company-meta {
        display: flex; gap: 1.5rem; margin-top: 0.5rem;
        flex-wrap: wrap;
    }
    .company-badge {
        background: #1a2e50;
        border: 1px solid #234;
        border-radius: 6px;
        padding: 0.2rem 0.7rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #7eb8f7;
    }

    /* Section headers */
    .section-header {
        font-size: 1rem;
        font-weight: 700;
        color: #7eb8f7;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid #1e2d4a;
    }

    /* Status badges */
    .badge-trained {
        background: #0a2e1a;
        color: #00e676;
        border: 1px solid #00e67640;
        padding: 0.15rem 0.6rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-untrained {
        background: #2e1a0a;
        color: #ff9800;
        border: 1px solid #ff980040;
        padding: 0.15rem 0.6rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Sidebar search */
    .stTextInput input, .stSelectbox select {
        background: #111827 !important;
        border: 1px solid #1e3a5f !important;
        color: #e8eaf0 !important;
        border-radius: 8px !important;
    }
    .stSlider > div > div { background: #1a2540 !important; }

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #0057b8, #0099e6) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.5rem !important;
        width: 100% !important;
        letter-spacing: 0.5px;
        transition: opacity 0.2s;
    }
    .stButton button:hover { opacity: 0.88; }

    /* Warning / info */
    .stAlert { border-radius: 10px !important; }

    /* No results */
    .no-model-msg {
        background: #1a1a0a;
        border: 1px dashed #ffd60040;
        border-radius: 10px;
        padding: 1.5rem;
        color: #ffd600;
        text-align: center;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_stock_master() -> pd.DataFrame:
    if not Path(STOCK_MASTER_FILE).exists():
        return pd.DataFrame(columns=["SYMBOL", "NAME OF COMPANY", "YF_SYMBOL", "ISIN NUMBER"])
    df = pd.read_excel(STOCK_MASTER_FILE)
    df = df.dropna(subset=["YF_SYMBOL"])
    df["YF_SYMBOL"]       = df["YF_SYMBOL"].astype(str).str.strip()
    df["SYMBOL"]          = df["SYMBOL"].astype(str).str.strip()
    df["NAME OF COMPANY"] = df["NAME OF COMPANY"].astype(str).str.strip()
    return df


@st.cache_data(ttl=300)
def fetch_stock_history(yf_symbol: str) -> pd.DataFrame | None:
    try:
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(start=START_DATE, auto_adjust=True)
        if df.empty:
            return None
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception:
        return None


def get_trained_symbols() -> set:
    if not MODELS_DIR.exists():
        return set()
    return {f.stem.replace("_model", "").replace("_", ".").upper()
            for f in MODELS_DIR.glob("*_model.keras")}


def load_meta(symbol_safe: str) -> dict | None:
    meta_path = MODELS_DIR / f"{symbol_safe}_meta.json"
    if not meta_path.exists():
        return None
    with open(meta_path) as f:
        return json.load(f)


def predict_future_prices(yf_symbol: str, n_days: int) -> pd.DataFrame | None:
    symbol_safe = yf_symbol.replace(".", "_").replace("^", "").replace("=", "")
    model_path  = MODELS_DIR / f"{symbol_safe}_model.keras"
    scaler_path = MODELS_DIR / f"{symbol_safe}_scaler.pkl"

    if not model_path.exists():
        return None

    try:
        model  = tf.keras.models.load_model(model_path)
        scaler = joblib.load(scaler_path)

        df_recent = fetch_stock_history(yf_symbol)
        if df_recent is None or len(df_recent) < SEQ_LENGTH:
            meta     = load_meta(symbol_safe)
            last_seq = np.array(meta["last_sequence"]) if meta else None
        else:
            close_arr = df_recent["Close"].values.reshape(-1, 1)
            scaled    = scaler.transform(close_arr).flatten()
            last_seq  = scaled[-SEQ_LENGTH:]

        if last_seq is None:
            return None

        # Iterative multi-step forecast
        current_seq = last_seq.copy()
        preds_scaled = []
        for _ in range(n_days):
            inp = current_seq[-SEQ_LENGTH:].reshape(1, SEQ_LENGTH, 1)
            p   = model.predict(inp, verbose=0)[0, 0]
            preds_scaled.append(p)
            current_seq = np.append(current_seq, p)

        pred_prices = scaler.inverse_transform(
            np.array(preds_scaled).reshape(-1, 1)
        ).flatten()

        last_date    = df_recent.index[-1] if df_recent is not None else datetime.now()
        future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=n_days)

        return pd.DataFrame({"Date": future_dates, "Predicted_Close": pred_prices})

    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


def search_stocks(query: str, df_master: pd.DataFrame) -> pd.DataFrame:
    if not query or len(query) < 1:
        return pd.DataFrame()
    q = query.upper().strip()
    mask = (
        df_master["SYMBOL"].str.contains(q, na=False) |
        df_master["NAME OF COMPANY"].str.upper().str.contains(q, na=False) |
        df_master["YF_SYMBOL"].str.upper().str.contains(q, na=False)
    )
    return df_master[mask].head(20)


# ─── Plotly Chart Helpers ─────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor="#0a0e1a",
    plot_bgcolor="#0d1220",
    font=dict(color="#9aa8c0", family="Syne, sans-serif", size=12),
    xaxis=dict(gridcolor="#1a2540", showgrid=True, zeroline=False),
    yaxis=dict(gridcolor="#1a2540", showgrid=True, zeroline=False),
    margin=dict(l=10, r=10, t=40, b=10),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#111827", font_color="#e8eaf0"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font_color="#9aa8c0"),
)


def make_price_chart(df_hist: pd.DataFrame, pred_df: pd.DataFrame | None,
                     company_name: str, yf_symbol: str, show_candles: bool) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
        subplot_titles=["", "Volume"]
    )

    if show_candles:
        fig.add_trace(go.Candlestick(
            x=df_hist.index,
            open=df_hist["Open"], high=df_hist["High"],
            low=df_hist["Low"],  close=df_hist["Close"],
            name="OHLC",
            increasing_line_color="#00e676",
            decreasing_line_color="#ff4444",
            increasing_fillcolor="#00e67620",
            decreasing_fillcolor="#ff444420",
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(
            x=df_hist.index, y=df_hist["Close"],
            name="Close Price",
            line=dict(color="#00d4ff", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(0,212,255,0.05)"
        ), row=1, col=1)

    # 20-day MA
    ma20 = df_hist["Close"].rolling(20).mean()
    fig.add_trace(go.Scatter(
        x=df_hist.index, y=ma20,
        name="MA20",
        line=dict(color="#ffd600", width=1, dash="dot"),
        opacity=0.8
    ), row=1, col=1)

    # Future predictions
    if pred_df is not None and not pred_df.empty:
        # Connect last historical point to first prediction
        bridge_x = [df_hist.index[-1], pred_df["Date"].iloc[0]]
        bridge_y = [df_hist["Close"].iloc[-1], pred_df["Predicted_Close"].iloc[0]]
        fig.add_trace(go.Scatter(
            x=bridge_x, y=bridge_y,
            line=dict(color="#ff6b35", width=2, dash="dot"),
            showlegend=False, hoverinfo="skip"
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=pred_df["Date"], y=pred_df["Predicted_Close"],
            name="🔮 Predicted",
            line=dict(color="#ff6b35", width=2.2),
            mode="lines+markers",
            marker=dict(size=5, color="#ff6b35", symbol="circle"),
            fill="tozeroy",
            fillcolor="rgba(255,107,53,0.06)"
        ), row=1, col=1)

        # Shaded future region
        fig.add_vrect(
            x0=df_hist.index[-1], x1=pred_df["Date"].iloc[-1],
            fillcolor="rgba(255,107,53,0.04)",
            layer="below", line_width=0
        )

    # Volume bars
    colors = ["#00e676" if c >= o else "#ff4444"
              for c, o in zip(df_hist["Close"], df_hist["Open"])]
    fig.add_trace(go.Bar(
        x=df_hist.index, y=df_hist["Volume"],
        name="Volume", marker_color=colors, opacity=0.6,
        showlegend=False
    ), row=2, col=1)

    fig.update_layout(
        title=dict(text=f"<b>{company_name}</b> <span style='color:#7eb8f7;font-size:13px'>{yf_symbol}</span>",
                   font=dict(size=16, color="#e8eaf0")),
        **CHART_LAYOUT,
        height=560,
        xaxis_rangeslider_visible=False,
    )
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Stock Predictor")
    st.markdown("<div style='height:4px;background:linear-gradient(90deg,#0057b8,#00d4ff);border-radius:2px;margin-bottom:1.2rem'></div>", unsafe_allow_html=True)

    df_master = load_stock_master()

    if df_master.empty:
        st.warning(f"`{STOCK_MASTER_FILE}` not found!\nIs file ko project folder mein rakho.")
        st.stop()

    st.markdown("**🔍 Search Stock**")
    search_query = st.text_input("Name / Symbol / YF Symbol", placeholder="e.g. Reliance, TCS, INFY.NS")

    # Search results
    selected_stock = None
    if search_query:
        results = search_stocks(search_query, df_master)
        if results.empty:
            st.caption("❌ Koi match nahi mila")
        else:
            trained_symbols = get_trained_symbols()
            options = []
            for _, r in results.iterrows():
                sym_safe = r["YF_SYMBOL"].replace(".", "_").upper()
                is_trained = (MODELS_DIR / f"{r['YF_SYMBOL'].replace('.','_')}_model.keras").exists()
                label = f"{'✅' if is_trained else '⬜'} {r['SYMBOL']} — {r['NAME OF COMPANY'][:28]}"
                options.append((label, r))

            if options:
                choice_labels = [o[0] for o in options]
                chosen_idx    = st.selectbox("Select Stock", range(len(options)),
                                             format_func=lambda i: choice_labels[i])
                selected_stock = options[chosen_idx][1]

    st.markdown("---")

    # Prediction settings
    st.markdown("**⚙️ Prediction Settings**")
    n_days = st.slider("Forecast Days", min_value=1, max_value=60, value=30, step=1)
    show_candles = st.toggle("Candlestick Chart", value=False)
    hist_days    = st.selectbox("History to Show", [90, 180, 365, 730, "All"], index=1)

    run_predict = st.button("🔮 Run Prediction", use_container_width=True)

    st.markdown("---")
    st.markdown("**📁 Trained Models**")
    model_files = list(MODELS_DIR.glob("*_model.keras")) if MODELS_DIR.exists() else []
    st.metric("Models Available", len(model_files))
    if model_files:
        st.caption(f"Last trained: {max(f.stat().st_mtime for f in model_files) and datetime.fromtimestamp(max(f.stat().st_mtime for f in model_files)).strftime('%d %b %Y %H:%M')}")


# ─── Main Panel ───────────────────────────────────────────────────────────────
if selected_stock is None:
    # Landing screen
    st.markdown("""
    <div style='text-align:center;padding:4rem 2rem;'>
        <div style='font-size:3.5rem;margin-bottom:1rem;'>📈</div>
        <div style='font-size:2rem;font-weight:800;color:#e8eaf0;margin-bottom:0.5rem'>
            NSE Stock Predictor
        </div>
        <div style='color:#6b7a99;font-size:1rem;max-width:480px;margin:0 auto;line-height:1.6'>
            Left sidebar mein koi bhi stock search karo.<br>
            LSTM model se price prediction dekho.<br>
            <span style='color:#7eb8f7'>2020 se poora historical data available hai.</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Quick stats
    if model_files:
        col1, col2, col3 = st.columns(3)
        log_path = MODELS_DIR / "training_log.csv"
        if log_path.exists():
            log_df      = pd.read_csv(log_path)
            success_df  = log_df[log_df["status"] == "SUCCESS"]
            avg_mape    = success_df["mape"].mean() if "mape" in success_df.columns else 0
            avg_rmse    = success_df["rmse"].mean() if "rmse" in success_df.columns else 0

            with col1:
                st.markdown(f"""<div class='metric-card green'>
                    <div class='metric-label'>Trained Models</div>
                    <div class='metric-value'>{len(model_files)}</div>
                    <div class='metric-sub'>NSE stocks</div>
                </div>""", unsafe_allow_html=True)
            with col2:
                st.markdown(f"""<div class='metric-card'>
                    <div class='metric-label'>Avg MAPE</div>
                    <div class='metric-value'>{avg_mape:.2f}%</div>
                    <div class='metric-sub'>mean absolute % error</div>
                </div>""", unsafe_allow_html=True)
            with col3:
                st.markdown(f"""<div class='metric-card yellow'>
                    <div class='metric-label'>Avg RMSE</div>
                    <div class='metric-value'>₹{avg_rmse:.1f}</div>
                    <div class='metric-sub'>root mean squared error</div>
                </div>""", unsafe_allow_html=True)
    st.stop()


# ─── Stock Selected — Show Dashboard ──────────────────────────────────────────
yf_sym      = selected_stock["YF_SYMBOL"]
company     = selected_stock["NAME OF COMPANY"]
symbol      = selected_stock["SYMBOL"]
isin        = selected_stock.get("ISIN NUMBER", "—")
symbol_safe = yf_sym.replace(".", "_").replace("^", "").replace("=", "")
model_exists = (MODELS_DIR / f"{symbol_safe}_model.keras").exists()

# Company header
badge_html = '<span class="badge-trained">✅ Model Trained</span>' if model_exists else \
             '<span class="badge-untrained">⬜ Not Trained Yet</span>'

st.markdown(f"""
<div class='company-header'>
    <div class='company-name'>{company}</div>
    <div class='company-meta'>
        <span class='company-badge'>{symbol}</span>
        <span class='company-badge'>{yf_sym}</span>
        <span class='company-badge'>ISIN: {isin}</span>
        {badge_html}
    </div>
</div>
""", unsafe_allow_html=True)

# Fetch historical data
with st.spinner("📡 Fetching market data from yfinance..."):
    df_hist = fetch_stock_history(yf_sym)

if df_hist is None or df_hist.empty:
    st.error(f"❌ `{yf_sym}` ke liye data nahi mila. Check karo internet connection ya symbol sahi hai.")
    st.stop()

# Trim history based on sidebar selection
if hist_days != "All":
    cutoff  = df_hist.index[-1] - pd.Timedelta(days=int(hist_days))
    df_plot = df_hist[df_hist.index >= cutoff]
else:
    df_plot = df_hist

# Run prediction
pred_df = None
if run_predict:
    if not model_exists:
        st.warning(f"⚠️ `{yf_sym}` ka model abhi train nahi hua. Notebook mein pehle train karo.")
    else:
        with st.spinner(f"🧠 LSTM model chala raha hoon — {n_days} days forecast..."):
            pred_df = predict_future_prices(yf_sym, n_days)
        if pred_df is None:
            st.error("Prediction failed. Model artifacts check karo.")
elif model_exists:
    # Auto-load last prediction silently
    pred_df = None  # only on button click

# ─── Metrics Row ──────────────────────────────────────────────────────────────
last_close  = df_hist["Close"].iloc[-1]
prev_close  = df_hist["Close"].iloc[-2] if len(df_hist) > 1 else last_close
day_change  = last_close - prev_close
day_pct     = (day_change / prev_close) * 100 if prev_close != 0 else 0
high_52w    = df_hist["Close"].tail(252).max()
low_52w     = df_hist["Close"].tail(252).min()
avg_vol_20  = df_hist["Volume"].tail(20).mean()

meta = load_meta(symbol_safe) if model_exists else None

col1, col2, col3, col4 = st.columns(4)
with col1:
    color = "green" if day_change >= 0 else "red"
    st.markdown(f"""<div class='metric-card {color}'>
        <div class='metric-label'>Last Close</div>
        <div class='metric-value'>₹{last_close:,.2f}</div>
        <div class='metric-sub'>{"▲" if day_change>=0 else "▼"} ₹{abs(day_change):.2f} ({day_pct:+.2f}%)</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>52W High / Low</div>
        <div class='metric-value'>₹{high_52w:,.0f}</div>
        <div class='metric-sub'>Low: ₹{low_52w:,.0f}</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""<div class='metric-card yellow'>
        <div class='metric-label'>Avg Volume (20d)</div>
        <div class='metric-value'>{avg_vol_20/1e6:.2f}M</div>
        <div class='metric-sub'>shares per day</div>
    </div>""", unsafe_allow_html=True)

with col4:
    if pred_df is not None and not pred_df.empty:
        next_pred = pred_df["Predicted_Close"].iloc[0]
        pred_chg  = next_pred - last_close
        pred_pct  = (pred_chg / last_close) * 100
        c = "green" if pred_chg >= 0 else "red"
        st.markdown(f"""<div class='metric-card {c}'>
            <div class='metric-label'>Next Day Prediction</div>
            <div class='metric-value'>₹{next_pred:,.2f}</div>
            <div class='metric-sub'>{"▲" if pred_chg>=0 else "▼"} ₹{abs(pred_chg):.2f} ({pred_pct:+.2f}%)</div>
        </div>""", unsafe_allow_html=True)
    elif meta:
        m = meta.get("metrics", {})
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Model Accuracy</div>
            <div class='metric-value'>{100 - m.get("mape",0):.1f}%</div>
            <div class='metric-sub'>RMSE: ₹{m.get("rmse",0):.2f} | MAPE: {m.get("mape",0):.2f}%</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Data Points</div>
            <div class='metric-value'>{len(df_hist):,}</div>
            <div class='metric-sub'>from {df_hist.index[0].strftime('%d %b %Y')}</div>
        </div>""", unsafe_allow_html=True)

# ─── Price Chart ──────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Price Chart</div>", unsafe_allow_html=True)
fig = make_price_chart(df_plot, pred_df, company, yf_sym, show_candles)
st.plotly_chart(fig, use_container_width=True)

# ─── Prediction Details ───────────────────────────────────────────────────────
if pred_df is not None and not pred_df.empty:
    st.markdown("<div class='section-header'>Prediction Details</div>", unsafe_allow_html=True)

    col_t, col_d = st.columns([1, 1])

    with col_t:
        # Prediction table
        display_df = pred_df.copy()
        display_df["Date"]            = display_df["Date"].dt.strftime("%d %b %Y (%a)")
        display_df["Predicted_Close"] = display_df["Predicted_Close"].apply(lambda x: f"₹{x:,.2f}")
        display_df.index = range(1, len(display_df) + 1)
        display_df.columns = ["Date", "Predicted Close"]
        st.dataframe(display_df, use_container_width=True, height=400)

    with col_d:
        # Prediction mini chart
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=pred_df["Date"], y=pred_df["Predicted_Close"],
            fill="tozeroy", fillcolor="rgba(255,107,53,0.12)",
            line=dict(color="#ff6b35", width=2),
            mode="lines+markers",
            marker=dict(size=6, color="#ff6b35"),
            name="Predicted"
        ))
        fig2.update_layout(
            title=dict(text=f"<b>{n_days}-Day Forecast</b>", font=dict(color="#e8eaf0")),
            **CHART_LAYOUT,
            height=400,
        )
        fig2.update_yaxes(title_text="Price (₹)")
        st.plotly_chart(fig2, use_container_width=True)

    # CSV Download
    st.markdown("<div class='section-header'>Download</div>", unsafe_allow_html=True)

    csv_df = pred_df.copy()
    csv_df.insert(0, "Company",   company)
    csv_df.insert(1, "YF_Symbol", yf_sym)
    csv_df.insert(2, "Last_Close", last_close)
    csv_df["Change_vs_Last"] = csv_df["Predicted_Close"] - last_close
    csv_df["Change_Pct"]     = (csv_df["Change_vs_Last"] / last_close * 100).round(2)

    csv_bytes = csv_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇️  Download {n_days}-Day Prediction CSV",
        data=csv_bytes,
        file_name=f"{symbol}_{n_days}day_prediction_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

# ─── Model Info ───────────────────────────────────────────────────────────────
if meta and not run_predict:
    with st.expander("🧠 Model Information"):
        m = meta.get("metrics", {})
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("RMSE",  f"₹{m.get('rmse', 0):.4f}")
        col_b.metric("MAE",   f"₹{m.get('mae',  0):.4f}")
        col_c.metric("MAPE",  f"{m.get('mape', 0):.4f}%")
        st.caption(f"🗓 Trained on: {meta.get('trained_on', '—')} | "
                   f"Sequence length: {meta.get('seq_length', 60)} days | "
                   f"Last close at training: ₹{meta.get('last_close', 0):.2f}")

elif not model_exists:
    st.markdown("""
    <div class='no-model-msg'>
        ⚠️ Is stock ka model abhi train nahi hua.<br>
        <strong>notebook → Cell 5</strong> mein batch training run karo ya<br>
        <strong>Cell 8</strong> mein sirf yeh stock retrain karo.
    </div>
    """, unsafe_allow_html=True)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;color:#2d3a55;font-size:0.75rem;padding:2rem 0 0.5rem;border-top:1px solid #111827;margin-top:2rem'>
    📈 Stock Predictor | LSTM Model | Data: yfinance | ⚠️ Sirf educational use ke liye — investment advice nahi hai
</div>
""", unsafe_allow_html=True)
