"""
Run using:
    streamlit run phase1/dashboard/app.py
"""

import json
import os
import pickle
import subprocess
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", ".."))
DATA_DIR = os.path.join(PROJECT_DIR, "phase1", "data")

WINDOW_METRICS_PATH    = os.path.join(DATA_DIR, "window_metrics.csv")
SESSION_REPORTS_PATH   = os.path.join(DATA_DIR, "session_reports.csv")
EVALUATION_SUMMARY_PATH = os.path.join(DATA_DIR, "evaluation_summary.json")
USER_PROFILE_PATH      = os.path.join(DATA_DIR, "user_profile.json")
MODEL_PATH             = os.path.join(DATA_DIR, "model.pkl")
LSTM_PREDICTIONS_PATH  = os.path.join(DATA_DIR, "lstm_predictions.csv")
SELF_REPORTS_PATH      = os.path.join(DATA_DIR, "self_reports.csv")
VISION_LOGGER_PATH     = os.path.join(PROJECT_DIR, "phase1", "vision", "vision_logger.py")

st.set_page_config(page_title="FocusLens", layout="wide", page_icon="◎", initial_sidebar_state="expanded")


# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;700&family=Outfit:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg:         #080a0f;
    --bg1:        #0d1017;
    --bg2:        #111620;
    --bg3:        #171d2b;
    --border:     rgba(255,255,255,0.07);
    --border-hi:  rgba(255,255,255,0.14);
    --accent:     #00d9c8;
    --accent-dim: rgba(0,217,200,0.12);
    --accent-glow:rgba(0,217,200,0.25);
    --amber:      #f59e0b;
    --amber-dim:  rgba(245,158,11,0.12);
    --red:        #ef4444;
    --red-dim:    rgba(239,68,68,0.12);
    --green:      #22c55e;
    --green-dim:  rgba(34,197,94,0.12);
    --blue:       #60a5fa;
    --blue-dim:   rgba(96,165,250,0.12);
    --text:       #e2e8f0;
    --text-mid:   #94a3b8;
    --text-low:   #475569;
    --mono:       'IBM Plex Mono', monospace;
    --sans:       'Outfit', sans-serif;
}

html, body, [class*="css"] {
    font-family: var(--sans);
    background-color: var(--bg) !important;
    color: var(--text);
}

#MainMenu, footer { visibility: hidden; }
.stDeployButton { display: none; }
header[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: none !important;
}
.block-container { padding: 2rem 2.5rem 4rem !important; max-width: 1400px; }

/* ─── Sidebar ─── */
section[data-testid="stSidebar"] {
    background: var(--bg1) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div { padding-top: 0 !important; }
section[data-testid="stSidebar"] .block-container {
    padding: 1.75rem 1.25rem 2rem !important;
}

/* ─── Radio nav ─── */
div[data-testid="stRadio"] label {
    font-family: var(--sans) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: var(--text-mid) !important;
    padding: 7px 12px !important;
    border-radius: 8px !important;
    transition: all 0.15s !important;
    cursor: pointer !important;
}
div[data-testid="stRadio"] label:hover {
    background: var(--bg3) !important;
    color: var(--text) !important;
}
div[data-testid="stRadio"] [aria-checked="true"] + label,
div[data-testid="stRadio"] label[data-checked="true"] {
    background: var(--accent-dim) !important;
    color: var(--accent) !important;
}

/* ─── Buttons ─── */
div.stButton > button {
    font-family: var(--sans) !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    border-radius: 10px !important;
    transition: all 0.18s ease !important;
    border: 1px solid var(--border-hi) !important;
    background: var(--bg3) !important;
    color: var(--text) !important;
    padding: 0.5rem 1rem !important;
}
div.stButton > button:hover {
    background: var(--bg2) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    box-shadow: 0 0 16px var(--accent-glow) !important;
}

/* ─── Selectbox ─── */
div[data-testid="stSelectbox"] > div > div {
    background: var(--bg2) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
    font-size: 13px !important;
}

/* ─── Dataframe ─── */
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
div[data-testid="stDataFrame"] iframe { border-radius: 12px; }

/* ─── Expander ─── */
details {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 4px 12px !important;
}
summary { font-size: 13px !important; color: var(--text-mid) !important; }

/* ─── Scrollbar ─── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg1); }
::-webkit-scrollbar-thumb { background: #2d3748; border-radius: 3px; }

/* ─── Custom components ─── */
.fl-logo {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 0 1.25rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.25rem;
}
.fl-logo-mark {
    width: 34px; height: 34px;
    background: linear-gradient(135deg, var(--accent) 0%, #0099cc 100%);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; font-weight: 800; color: #000;
    font-family: var(--mono);
    box-shadow: 0 0 20px var(--accent-glow);
    flex-shrink: 0;
}
.fl-logo-text { font-size: 17px; font-weight: 700; letter-spacing: -0.02em; color: var(--text); }
.fl-logo-sub  { font-size: 10px; color: var(--text-low); font-family: var(--mono); letter-spacing: 0.06em; margin-top: 1px; }

.fl-nav-label {
    font-size: 9px; font-weight: 700;
    letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--text-low); padding: 0 4px; margin-bottom: 4px;
}

.fl-page-hero {
    padding: 2rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.75rem;
}
.fl-page-eyebrow {
    font-size: 10px; font-weight: 700;
    letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--accent); font-family: var(--mono);
    margin-bottom: 6px;
}
.fl-page-title {
    font-size: 32px; font-weight: 800;
    letter-spacing: -0.03em; color: var(--text);
    line-height: 1.1; margin-bottom: 6px;
}
.fl-page-sub {
    font-size: 14px; color: var(--text-mid); font-weight: 400;
}

.fl-section {
    font-size: 10px; font-weight: 700;
    letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--text-low); font-family: var(--mono);
    margin: 2rem 0 0.75rem;
    display: flex; align-items: center; gap: 10px;
}
.fl-section::after {
    content: ''; flex: 1;
    height: 1px; background: var(--border);
}

.fl-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px 20px;
    position: relative; overflow: hidden;
    transition: border-color 0.2s, box-shadow 0.2s;
}
.fl-card:hover {
    border-color: var(--border-hi);
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
.fl-card-label {
    font-size: 10px; font-weight: 600;
    letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--text-low); font-family: var(--mono);
    margin-bottom: 8px;
}
.fl-card-value {
    font-size: 28px; font-weight: 700;
    letter-spacing: -0.03em; color: var(--text);
    line-height: 1; margin-bottom: 4px;
}
.fl-card-delta { font-size: 11px; font-weight: 600; font-family: var(--mono); margin-top: 6px; }
.fl-card-accent::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--accent), transparent);
    border-radius: 14px 14px 0 0;
}

.fl-alert {
    display: flex; align-items: flex-start;
    gap: 10px; padding: 11px 14px;
    border-radius: 10px; font-size: 13px;
    font-weight: 400; line-height: 1.6;
    margin-bottom: 8px; border: 1px solid transparent;
}
.fl-alert-success { background: var(--green-dim); color: #86efac; border-color: rgba(34,197,94,0.2); }
.fl-alert-warning { background: var(--amber-dim); color: #fcd34d; border-color: rgba(245,158,11,0.2); }
.fl-alert-info    { background: var(--blue-dim);  color: #93c5fd; border-color: rgba(96,165,250,0.2); }
.fl-alert-neutral { background: var(--bg3);       color: var(--text-mid); border-color: var(--border); }
.fl-alert-danger  { background: var(--red-dim);   color: #fca5a5; border-color: rgba(239,68,68,0.2); }

/* ─── Session Control Panel ─── */
.fl-session-panel {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
    position: relative;
    overflow: hidden;
}
.fl-session-panel::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at top left, rgba(0,217,200,0.04) 0%, transparent 60%);
    pointer-events: none;
}
.fl-session-title {
    font-size: 13px; font-weight: 700;
    letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--text-mid); font-family: var(--mono);
    margin-bottom: 18px;
}
.fl-status-badge {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 6px 14px; border-radius: 999px;
    font-size: 12px; font-weight: 600;
    font-family: var(--mono); letter-spacing: 0.04em;
    margin-bottom: 16px;
}
.fl-status-running {
    background: rgba(34,197,94,0.15);
    color: var(--green);
    border: 1px solid rgba(34,197,94,0.3);
    animation: pulse-badge 2s ease-in-out infinite;
}
.fl-status-idle {
    background: var(--bg3);
    color: var(--text-low);
    border: 1px solid var(--border);
}
.fl-status-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: currentColor;
}
.fl-status-running .fl-status-dot {
    animation: blink-dot 1s ease-in-out infinite;
}
@keyframes pulse-badge {
    0%,100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
    50%      { box-shadow: 0 0 12px 2px rgba(34,197,94,0.2); }
}
@keyframes blink-dot {
    0%,100% { opacity: 1; }
    50%      { opacity: 0.3; }
}
.fl-instruction {
    display: flex; align-items: center; gap: 8px;
    padding: 10px 14px;
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 10px;
    font-size: 12px; color: var(--text-mid);
    font-family: var(--mono);
    margin-top: 4px;
}
.fl-kbd {
    display: inline-flex; align-items: center; justify-content: center;
    background: var(--bg2); border: 1px solid var(--border-hi);
    border-radius: 5px; padding: 1px 7px;
    font-size: 11px; font-weight: 700;
    color: var(--accent); font-family: var(--mono);
}

/* ─── Session start button ─── */
.fl-start-btn > div.stButton > button {
    background: linear-gradient(135deg, rgba(0,217,200,0.15) 0%, rgba(0,150,140,0.1) 100%) !important;
    border: 1px solid rgba(0,217,200,0.4) !important;
    color: var(--accent) !important;
    font-size: 14px !important; font-weight: 700 !important;
    padding: 0.65rem 1.25rem !important;
    border-radius: 12px !important;
    letter-spacing: 0.03em;
    width: 100% !important;
}
.fl-start-btn > div.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,217,200,0.25) 0%, rgba(0,150,140,0.18) 100%) !important;
    box-shadow: 0 0 24px var(--accent-glow) !important;
    transform: translateY(-1px);
}
.fl-stop-btn > div.stButton > button {
    background: rgba(239,68,68,0.1) !important;
    border: 1px solid rgba(239,68,68,0.35) !important;
    color: #fca5a5 !important;
    font-size: 13px !important; font-weight: 600 !important;
    padding: 0.6rem 1.2rem !important;
    border-radius: 12px !important;
    width: 100% !important;
}
.fl-stop-btn > div.stButton > button:hover {
    background: rgba(239,68,68,0.2) !important;
    box-shadow: 0 0 20px rgba(239,68,68,0.2) !important;
}

/* ─── Comparison bars ─── */
.compare-wrap { padding: 4px 0; }
.compare-row  { display: flex; align-items: center; gap: 10px; font-size: 12px; margin-bottom: 8px; }
.compare-label { width: 110px; color: var(--text-mid); flex-shrink: 0; font-family: var(--mono); }
.compare-track { flex: 1; height: 5px; background: var(--bg3); border-radius: 3px; overflow: hidden; }
.compare-fill  { height: 100%; border-radius: 3px; transition: width 0.6s ease; }
.compare-val   { width: 38px; text-align: right; font-weight: 700; font-size: 12px; font-family: var(--mono); }

.insight-item { display: flex; gap: 12px; padding: 12px 0; border-bottom: 1px solid var(--border); font-size: 13px; color: var(--text-mid); line-height: 1.65; }
.insight-item:last-child { border-bottom: none; }
.insight-dot  { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; margin-top: 8px; }

/* ─── Stagger fade-in ─── */
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fl-fade { animation: fadeSlideUp 0.45s ease both; }
.fl-fade-1 { animation-delay: 0.05s; }
.fl-fade-2 { animation-delay: 0.10s; }
.fl-fade-3 { animation-delay: 0.15s; }
.fl-fade-4 { animation-delay: 0.20s; }
</style>
""", unsafe_allow_html=True)


# ── Chart palette ─────────────────────────────────────────────────────────────
CHART_BG      = "#0d1017"
COLOR_PRIMARY = "#00d9c8"
COLOR_ACCENT  = "#60a5fa"
COLOR_WARN    = "#f59e0b"
COLOR_DANGER  = "#ef4444"
COLOR_MUTED   = "#334155"
COLOR_GRID    = "#1e2a3a"
COLOR_TEXT    = "#94a3b8"

plt.rcParams.update({
    "font.family":       "monospace",
    "font.size":         10,
    "axes.facecolor":    CHART_BG,
    "figure.facecolor":  CHART_BG,
    "axes.edgecolor":    COLOR_GRID,
    "axes.linewidth":    0.6,
    "grid.color":        COLOR_GRID,
    "grid.linewidth":    0.5,
    "xtick.color":       COLOR_TEXT,
    "ytick.color":       COLOR_TEXT,
    "text.color":        COLOR_TEXT,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data
def load_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not load {os.path.basename(path)}: {exc}")
        return pd.DataFrame()


@st.cache_data
def load_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        st.warning(f"Could not load {os.path.basename(path)}: {exc}")
        return {}


def load_model_bundle(path):
    if not os.path.exists(path):
        return None
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        pass
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


# ── Normalisation ─────────────────────────────────────────────────────────────
def normalize_windows(df):
    if df.empty:
        return df
    numeric_cols = [
        "window_start_ts", "window_end_ts", "window_duration_sec", "avg_ear",
        "avg_blink_duration", "window_perclos", "head_movement_variance",
        "blink_rate_variability", "ear_trend", "focus_trend", "time_since_last_blink",
        "focus_score", "focus_score_smooth", "fatigue_score", "deviation_score",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["decline_flag", "break_recommended"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().eq("true")
    if "window_start_ts" in df.columns:
        df["window_time"] = pd.to_datetime(df["window_start_ts"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    return df


def normalize_sessions(df):
    if df.empty:
        return df
    numeric_cols = [
        "session_start_ts", "session_end_ts", "session_duration_min", "window_count",
        "avg_focus_score", "avg_focus_score_smooth", "peak_focus_score",
        "peak_focus_window_start_ts", "decline_onset_min", "break_count",
        "stable_window_ratio", "self_report_focus",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "session_start_ts" in df.columns:
        df["session_start_time"] = pd.to_datetime(df["session_start_ts"], unit="s", errors="coerce")
    return df


# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt(value, precision=2):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    return str(value)


def latest_session_id(session_df, window_df):
    if not session_df.empty and "session_id" in session_df.columns:
        valid = session_df["session_id"].dropna()
        if not valid.empty:
            return valid.iloc[-1]
    if not window_df.empty and "session_id" in window_df.columns:
        valid = window_df["session_id"].dropna()
        valid = valid[valid.astype(str).str.strip() != ""]
        if not valid.empty:
            return valid.iloc[-1]
    return None


def session_windows(window_df, session_id):
    if window_df.empty:
        return pd.DataFrame()
    if session_id in [None, "All Sessions"] or "session_id" not in window_df.columns:
        return window_df.copy()
    return window_df[window_df["session_id"] == session_id].copy()


def session_report(session_df, session_id):
    if session_df.empty or "session_id" not in session_df.columns or session_id in [None, "All Sessions"]:
        return None
    rows = session_df[session_df["session_id"] == session_id]
    if rows.empty:
        return None
    return rows.iloc[-1]


# ── UI helpers ────────────────────────────────────────────────────────────────
def metric_card(label, value, delta_text="", delta_type="flat", accent=False):
    delta_colors = {"up": "#22c55e", "down": "#ef4444", "flat": "#64748b"}
    delta_html = (
        f'<div class="fl-card-delta" style="color:{delta_colors.get(delta_type,"#64748b")}">'
        f'{"▲" if delta_type=="up" else ("▼" if delta_type=="down" else "—")} {delta_text}</div>'
        if delta_text else ""
    )
    accent_cls = "fl-card-accent" if accent else ""
    st.markdown(f"""
    <div class="fl-card {accent_cls}">
        <div class="fl-card-label">{label}</div>
        <div class="fl-card-value">{value}</div>
        {delta_html}
    </div>""", unsafe_allow_html=True)


def alert(text, kind="info"):
    icon = {"success": "✓", "warning": "⚠", "info": "ℹ", "neutral": "·", "danger": "✕"}.get(kind, "·")
    st.markdown(
        f'<div class="fl-alert fl-alert-{kind}"><span>{icon}</span><span>{text}</span></div>',
        unsafe_allow_html=True,
    )


def section_title(text):
    st.markdown(f'<div class="fl-section">{text}</div>', unsafe_allow_html=True)


def page_header(eyebrow, title, subtitle=""):
    st.markdown(f"""
    <div class="fl-page-hero fl-fade">
        <div class="fl-page-eyebrow">{eyebrow}</div>
        <div class="fl-page-title">{title}</div>
        {"" if not subtitle else f'<div class="fl-page-sub">{subtitle}</div>'}
    </div>""", unsafe_allow_html=True)


def comparison_bars(rows):
    html = '<div class="compare-wrap">'
    for label, value, max_val, color in rows:
        pct = min(100, max(0, (value / max_val * 100))) if max_val else 0
        html += f"""
        <div class="compare-row">
            <div class="compare-label">{label}</div>
            <div class="compare-track">
                <div class="compare-fill" style="width:{pct:.1f}%;background:{color};"></div>
            </div>
            <div class="compare-val" style="color:{color};">{value:.1f}</div>
        </div>"""
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def insight_list(items):
    dot_colors = [COLOR_PRIMARY, COLOR_ACCENT, COLOR_WARN, COLOR_DANGER, "#64748b"]
    html = ""
    for i, item in enumerate(items):
        c = dot_colors[i % len(dot_colors)]
        html += (f'<div class="insight-item">'
                 f'<div class="insight-dot" style="background:{c};"></div>'
                 f'<div>{item}</div></div>')
    st.markdown(html, unsafe_allow_html=True)


# ── Chart helpers ─────────────────────────────────────────────────────────────
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_GRID)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(colors=COLOR_TEXT, labelsize=9)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.5, alpha=0.8)
    ax.set_facecolor(CHART_BG)


def plot_focus_trend(df):
    if df.empty or "focus_score_smooth" not in df.columns:
        st.info("No focus trend data available yet.")
        return
    plot_df = df.dropna(subset=["focus_score_smooth"]).reset_index(drop=True)
    if plot_df.empty:
        st.info("No smoothed focus score values available yet.")
        return

    x = plot_df["window_time"] if "window_time" in plot_df.columns else plot_df.index + 1
    fig, ax = plt.subplots(figsize=(12, 3.4))
    fig.patch.set_facecolor(CHART_BG)

    ax.fill_between(x, plot_df["focus_score_smooth"], alpha=0.1, color=COLOR_PRIMARY)
    ax.plot(x, plot_df["focus_score_smooth"], color=COLOR_PRIMARY, linewidth=2,
            solid_capstyle="round", zorder=3)

    peak_idx = plot_df["focus_score_smooth"].idxmax()
    ax.scatter(x.iloc[peak_idx], plot_df.loc[peak_idx, "focus_score_smooth"],
               color=COLOR_PRIMARY, s=90, zorder=5, edgecolors="#080a0f", linewidths=2)

    if "decline_flag" in plot_df.columns:
        d = plot_df[plot_df["decline_flag"]]
        if not d.empty:
            dx = d["window_time"] if "window_time" in d.columns else d.index + 1
            ax.scatter(dx, d["focus_score_smooth"], color=COLOR_WARN, s=55, zorder=4,
                       edgecolors="#080a0f", linewidths=1.2, label="Decline")

    if "break_recommended" in plot_df.columns:
        b = plot_df[plot_df["break_recommended"]]
        if not b.empty:
            bx = b["window_time"] if "window_time" in b.columns else b.index + 1
            ax.scatter(bx, b["focus_score_smooth"], color=COLOR_DANGER, s=90, marker="X",
                       zorder=5, label="Break needed")

    ax.set_ylabel("Smoothed focus", fontsize=9, color=COLOR_TEXT)
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.2,
              edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT,
              facecolor=CHART_BG)
    _style_ax(ax)
    fig.tight_layout(pad=0.4)
    st.pyplot(fig, clear_figure=True)


def plot_session_progress(session_df):
    if session_df.empty or "avg_focus_score" not in session_df.columns:
        st.info("No session progress data available yet.")
        return
    plot_df = session_df.dropna(subset=["avg_focus_score"]).reset_index(drop=True)
    if plot_df.empty:
        st.info("No average focus scores available yet.")
        return

    x = plot_df["session_start_time"] if "session_start_time" in plot_df.columns else plot_df.index + 1
    fig, ax = plt.subplots(figsize=(12, 3.2))
    fig.patch.set_facecolor(CHART_BG)
    ax.fill_between(x, plot_df["avg_focus_score"], alpha=0.08, color=COLOR_ACCENT)
    ax.plot(x, plot_df["avg_focus_score"], marker="o", color=COLOR_ACCENT, linewidth=2,
            markersize=5, markeredgecolor="#080a0f", markeredgewidth=1.5, zorder=3)
    ax.set_ylabel("Avg focus score", fontsize=9, color=COLOR_TEXT)
    ax.set_ylim(0, 108)
    _style_ax(ax)
    fig.tight_layout(pad=0.4)
    st.pyplot(fig, clear_figure=True)


def plot_feature_importance(model_bundle):
    if not model_bundle:
        st.info("No trained model found yet.")
        return
    model = model_bundle.get("model")
    feature_names = model_bundle.get("feature_names", [])
    if not model or not feature_names:
        st.info("Model metadata is incomplete.")
        return
    regressor = model.named_steps.get("regressor") if hasattr(model, "named_steps") else model
    if not hasattr(regressor, "feature_importances_"):
        st.info("Feature importance only available for tree-based models.")
        return

    imp_df = pd.DataFrame({"feature": feature_names, "importance": regressor.feature_importances_})
    imp_df = imp_df.sort_values("importance", ascending=True)
    threshold = imp_df["importance"].quantile(0.7)
    colors = [COLOR_PRIMARY if v >= threshold else COLOR_MUTED for v in imp_df["importance"]]

    fig, ax = plt.subplots(figsize=(10, max(3, len(imp_df) * 0.38)))
    fig.patch.set_facecolor(CHART_BG)
    ax.barh(imp_df["feature"], imp_df["importance"], color=colors, height=0.6)
    ax.set_xlabel("Importance", fontsize=9, color=COLOR_TEXT)
    _style_ax(ax)
    ax.grid(axis="x", color=COLOR_GRID, linewidth=0.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(pad=0.4)
    st.pyplot(fig, clear_figure=True)


def plot_tod_bars(bucket_avg, best_bucket):
    fig, ax = plt.subplots(figsize=(6, 3.0))
    fig.patch.set_facecolor(CHART_BG)
    buckets = bucket_avg.index.tolist()
    vals    = bucket_avg.values
    colors  = [COLOR_PRIMARY if b == best_bucket else COLOR_MUTED for b in buckets]
    bars    = ax.bar(buckets, vals, color=colors, width=0.45, zorder=3)

    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{val:.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="700", color=COLOR_TEXT)

    ax.set_ylim(0, min(105, max(vals) * 1.28))
    ax.set_ylabel("Avg focus score", fontsize=9, color=COLOR_TEXT)
    _style_ax(ax)
    fig.tight_layout(pad=0.4)
    st.pyplot(fig, clear_figure=True)


def plot_model_comparison(merged_df, self_report_points=None):
    if merged_df.empty:
        st.info("No comparison data available.")
        return

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor(CHART_BG)

    x = merged_df["elapsed_min"]
    ax.plot(x, merged_df["focus_score"], color=COLOR_PRIMARY, linewidth=2,
            label="Random Forest", solid_capstyle="round", zorder=3)
    ax.fill_between(x, merged_df["focus_score"], alpha=0.08, color=COLOR_PRIMARY)

    ax.plot(x, merged_df["lstm_focus_score"], color=COLOR_ACCENT, linewidth=2,
            label="LSTM", linestyle="--", solid_capstyle="round", zorder=3)
    ax.fill_between(x, merged_df["lstm_focus_score"], alpha=0.06, color=COLOR_ACCENT)

    if self_report_points is not None and not self_report_points.empty:
        ax.scatter(self_report_points["elapsed_min"],
                   self_report_points["self_report_score_100"],
                   color=COLOR_WARN, s=70, zorder=5, edgecolors="#080a0f",
                   linewidths=1.5, label="Self Report", marker="D")

    ax.set_xlabel("Elapsed time (min)", fontsize=9, color=COLOR_TEXT)
    ax.set_ylabel("Focus score (0\u2013100)", fontsize=9, color=COLOR_TEXT)
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.2,
              edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT, facecolor=CHART_BG)
    _style_ax(ax)
    fig.tight_layout(pad=0.4)
    st.pyplot(fig, clear_figure=True)


# ── Business logic ────────────────────────────────────────────────────────────
def best_focus_period(df):
    if df.empty or "focus_score_smooth" not in df.columns:
        return "Not enough data"
    scored = df.dropna(subset=["focus_score_smooth"]).copy()
    if scored.empty:
        return "Not enough data"
    cutoff = scored["focus_score_smooth"].quantile(0.75)
    top = scored[scored["focus_score_smooth"] >= cutoff]
    if top.empty:
        return "Not enough data"
    start = top["window_time"].min() if "window_time" in top.columns else None
    end   = top["window_time"].max() if "window_time" in top.columns else None
    if start is None or end is None or pd.isna(start) or pd.isna(end):
        return f"Top {len(top)} high-focus windows"
    return f"{start.strftime('%H:%M')} – {end.strftime('%H:%M')}"


def trend_label(df):
    if df.empty or "focus_score_smooth" not in df.columns:
        return "Not enough data"
    scored = df.dropna(subset=["focus_score_smooth"])
    if len(scored) < 3:
        return "Not enough data"
    split = max(1, len(scored) // 3)
    first = scored.head(split)["focus_score_smooth"].mean()
    last  = scored.tail(split)["focus_score_smooth"].mean()
    delta = last - first
    if delta > 5:
        return "Improving"
    if delta < -5:
        return "Declining"
    return "Stable"


def compute_stability(df):
    if df.empty or "focus_score_smooth" not in df.columns:
        return None, None, "—"
    std = df["focus_score_smooth"].dropna().std()
    if pd.isna(std):
        return None, None, "—"
    val = 1 / (1 + std)
    pct = val * 100
    label = "High" if pct > 80 else ("Moderate" if pct >= 50 else "Low")
    return val, pct, label


def session_type_classification(df, avg_focus, stability, trend):
    if df.empty:
        return "Unknown"
    if avg_focus is not None and avg_focus > 70 and stability is not None and stability > 0.6:
        return "Deep Work"
    if avg_focus is not None and avg_focus < 40:
        return "Distracted"
    if trend == "Declining":
        return "Fatigue"
    return "Mixed"


def compute_tod_bucket(session_df):
    if session_df.empty or "session_start_time" not in session_df.columns:
        return None, None
    tod_df = session_df.dropna(subset=["session_start_time", "avg_focus_score"]).copy()
    if tod_df.empty:
        return None, None
    tod_df["hour"] = tod_df["session_start_time"].dt.hour
    tod_df["bucket"] = tod_df["hour"].apply(
        lambda h: "Morning" if 6 <= h < 12 else ("Afternoon" if 12 <= h < 18 else "Evening")
    )
    bucket_avg = (
        tod_df.groupby("bucket")["avg_focus_score"]
        .mean()
        .reindex(["Morning", "Afternoon", "Evening"])
        .dropna()
    )
    if bucket_avg.empty:
        return None, None
    return bucket_avg, bucket_avg.idxmax()


def generate_insights(df, session_df, best_tod_bucket=None, session_type=None):
    insights = []
    if not df.empty and "focus_score_smooth" in df.columns:
        scored = df.dropna(subset=["focus_score_smooth"])
        if not scored.empty:
            if "decline_flag" in scored.columns and scored["decline_flag"].any():
                first_decline = scored[scored["decline_flag"]].iloc[0]
                if "window_start_ts" in scored.columns:
                    onset = (first_decline["window_start_ts"] - scored.iloc[0]["window_start_ts"]) / 60.0
                    insights.append(f"Focus declines after approximately {max(onset, 0):.1f} minutes.")
            else:
                insights.append("No clear decline point detected in the selected window range.")

            trend = trend_label(scored)
            insights.append(f"Overall trend for the selected session is: {trend}.")

            variability = scored["focus_score_smooth"].std()
            if pd.notna(variability):
                if variability > 15:
                    insights.append("Focus variability is high — suggesting an unstable work rhythm.")
                else:
                    insights.append("Focus variability is low — consistent session detected.")

            midpoint = len(scored) // 2
            if midpoint > 0:
                early = scored.head(midpoint)["focus_score_smooth"].mean()
                late  = scored.tail(len(scored) - midpoint)["focus_score_smooth"].mean()
                insights.append(
                    "Best performance appears earlier in the session." if early >= late
                    else "Best performance appears later in the session."
                )

    if best_tod_bucket:
        insights.append(f"You perform best in the {best_tod_bucket}.")
    if session_type:
        insights.append(f"Session classified as: {session_type}.")
    if session_df.empty:
        insights.append("Run more sessions to unlock stronger progress and consistency insights.")
    return insights or ["Not enough data yet. Run a focus session first."]


# ── Session process helpers ───────────────────────────────────────────────────
def is_process_running():
    proc = st.session_state.get("focus_process")
    if proc is None:
        return False
    return proc.poll() is None


def start_focus_session():
    if is_process_running():
        return
    try:
        import sys

        proc = subprocess.Popen(
    [sys.executable, VISION_LOGGER_PATH, "run"],
)
        st.session_state["focus_process"] = proc
        st.session_state["session_start_time"] = time.time()
    except Exception as e:
        st.error(f"Failed to start session: {e}")


def stop_focus_session():
    proc = st.session_state.get("focus_process")
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
    st.session_state["focus_process"] = None
    st.session_state["session_start_time"] = None


# ── Load data ─────────────────────────────────────────────────────────────────
window_df    = normalize_windows(load_csv(WINDOW_METRICS_PATH))
session_df   = normalize_sessions(load_csv(SESSION_REPORTS_PATH))
evaluation   = load_json(EVALUATION_SUMMARY_PATH)
profile      = load_json(USER_PROFILE_PATH)
model_bundle = load_model_bundle(MODEL_PATH)
lstm_df         = load_csv(LSTM_PREDICTIONS_PATH)
self_reports_df = load_csv(SELF_REPORTS_PATH)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="fl-logo">
        <div class="fl-logo-mark">◎</div>
        <div>
            <div class="fl-logo-text">FocusLens</div>
            <div class="fl-logo-sub">VISION · ANALYTICS</div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="fl-nav-label">Navigation</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["Home", "Session Analysis", "Progress", "Insights", "Model Comparison", "Profile"],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    if st.button("↺  Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("<div style='height:16px; border-top:1px solid rgba(255,255,255,0.06); margin-top:8px;'></div>",
                unsafe_allow_html=True)

    st.markdown('<div class="fl-nav-label">Session filter</div>', unsafe_allow_html=True)

    session_ids = []
    if not window_df.empty and "session_id" in window_df.columns:
        session_ids = sorted(
            [sid for sid in window_df["session_id"].dropna().unique() if str(sid).strip()]
        )

    default_session = latest_session_id(session_df, window_df)
    default_index   = (session_ids.index(default_session) + 1) if default_session in session_ids else 0

    selected_session = st.selectbox(
        "Session", ["All Sessions"] + session_ids,
        index=default_index, label_visibility="collapsed",
    )

    # ── Live status indicator in sidebar
    st.markdown("<div style='height:16px; border-top:1px solid rgba(255,255,255,0.06); margin-top:12px;'></div>",
                unsafe_allow_html=True)
    st.markdown('<div class="fl-nav-label">Camera session</div>', unsafe_allow_html=True)
    if is_process_running():
        elapsed = int(time.time() - (st.session_state.get("session_start_time") or time.time()))
        m, s = divmod(elapsed, 60)
        st.markdown(
            f'<div class="fl-status-badge fl-status-running">'
            f'<div class="fl-status-dot"></div> LIVE · {m:02d}:{s:02d}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="fl-status-badge fl-status-idle">'
            '<div class="fl-status-dot"></div> IDLE</div>',
            unsafe_allow_html=True,
        )


# ── Shared computed values ────────────────────────────────────────────────────
selected_windows  = session_windows(window_df, selected_session)
selected_report   = session_report(session_df, selected_session)
stability_val, stability_pct, stab_label = compute_stability(selected_windows)
avg_focus_val  = (selected_windows["focus_score"].mean()
                  if not selected_windows.empty and "focus_score" in selected_windows.columns else None)
peak_focus_val = (selected_windows["focus_score"].max()
                  if not selected_windows.empty and "focus_score" in selected_windows.columns else None)
trend_val      = trend_label(selected_windows)
session_type   = session_type_classification(selected_windows, avg_focus_val, stability_val, trend_val)
bucket_avg, best_tod_bucket = compute_tod_bucket(session_df)


# ════════════════════════════════════════════════════════════════════════════
# HOME
# ════════════════════════════════════════════════════════════════════════════
if page == "Home":
    page_header("DASHBOARD", "Focus Analytics", "Webcam-derived focus signals and personalized session feedback.")

    # ─── Session Control ─────────────────────────────────────────────────────
    section_title("Session Control")

    with st.container():
        st.markdown('<div class="fl-session-panel">', unsafe_allow_html=True)
        st.markdown('<div class="fl-session-title">◉ Camera Session Manager</div>', unsafe_allow_html=True)

        running = is_process_running()

        # Status badge
        if running:
            elapsed = int(time.time() - (st.session_state.get("session_start_time") or time.time()))
            m, s = divmod(elapsed, 60)
            st.markdown(
                f'<div class="fl-status-badge fl-status-running">'
                f'<div class="fl-status-dot"></div>&nbsp;Session Running · {m:02d}:{s:02d} elapsed</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="fl-status-badge fl-status-idle">'
                '<div class="fl-status-dot"></div>&nbsp;No Active Session</div>',
                unsafe_allow_html=True,
            )

        col_start, col_stop, col_spacer = st.columns([1, 1, 2])

        with col_start:
            st.markdown('<div class="fl-start-btn">', unsafe_allow_html=True)
            if st.button("▶  Start Focus Session", disabled=running, use_container_width=True):
                start_focus_session()
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        with col_stop:
            st.markdown('<div class="fl-stop-btn">', unsafe_allow_html=True)
            if st.button("■  Stop Session", disabled=not running, use_container_width=True):
                stop_focus_session()
                st.cache_data.clear()
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # Instruction row
        st.markdown("""
        <div class="fl-instruction">
            <span>💡</span>
            <span>Press&nbsp;<span class="fl-kbd">ESC</span>&nbsp;in the camera window to end the session naturally</span>
        </div>""", unsafe_allow_html=True)

        # Post-session refresh prompt
        if not running and st.session_state.get("session_start_time"):
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            alert("Session ended. Click <strong>↺ Refresh data</strong> in the sidebar to load new results.", "info")

        st.markdown('</div>', unsafe_allow_html=True)

    # ─── Overview metrics ─────────────────────────────────────────────────────
    section_title("Overview")

    latest = (selected_windows.dropna(subset=["focus_score"]).tail(1)
              if not selected_windows.empty and "focus_score" in selected_windows.columns
              else pd.DataFrame())
    latest_score = latest.iloc[0]["focus_score"] if not latest.empty else None

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="fl-fade fl-fade-1">', unsafe_allow_html=True)
        metric_card("Latest focus score", fmt(latest_score), accent=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="fl-fade fl-fade-2">', unsafe_allow_html=True)
        metric_card("Sessions completed", fmt(profile.get("sessions_completed"), 0))
        st.markdown('</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="fl-fade fl-fade-3">', unsafe_allow_html=True)
        metric_card("Rolling avg focus", fmt(profile.get("rolling_avg_focus_score")))
        st.markdown('</div>', unsafe_allow_html=True)

    # ─── Latest session metrics ───────────────────────────────────────────────
    section_title("Latest Session")

    if selected_report is None:
        alert("No session report available yet. Start your first session above.", "neutral")
    else:
        c1, c2, c3, c4 = st.columns(4)
        vals = [
            ("Avg focus",   fmt(selected_report.get("avg_focus_score"))),
            ("Peak focus",  fmt(selected_report.get("peak_focus_score"))),
            ("Breaks",      fmt(selected_report.get("break_count"), 0)),
            ("Self rating", fmt(selected_report.get("self_report_focus"), 0)),
        ]
        for col, (label, value), delay in zip([c1, c2, c3, c4], vals, range(1, 5)):
            with col:
                st.markdown(f'<div class="fl-fade fl-fade-{delay}">', unsafe_allow_html=True)
                metric_card(label, value)
                st.markdown('</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# SESSION ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Session Analysis":
    page_header("DEEP DIVE", "Session Analysis", "Focus trajectory, stability, classification, and personal comparison.")

    if selected_windows.empty:
        alert("No window data found for the selected session.", "warning")
    else:
        section_title("Key Metrics")
        stab_delta_type = "up" if stab_label == "High" else ("flat" if stab_label == "Moderate" else "down")
        decline_onset   = selected_report.get("decline_onset_min") if selected_report is not None else None

        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Avg focus",     fmt(avg_focus_val), accent=True)
        with c2: metric_card("Peak focus",    fmt(peak_focus_val))
        with c3: metric_card("Decline onset", f"{fmt(decline_onset)} min")
        with c4: metric_card(
            "Stability",
            f"{fmt(stability_pct, 0)}%" if stability_pct is not None else "—",
            delta_text=stab_label, delta_type=stab_delta_type,
        )

        section_title("Focus Trend")
        plot_focus_trend(selected_windows)

        col_left, col_right = st.columns(2)

        with col_left:
            section_title("Session Classification")
            type_alert = {
                "Deep Work":  ("success", "🎯 Deep Work — sustained high focus detected."),
                "Distracted": ("warning", "😵 Distracted — avg focus below threshold."),
                "Fatigue":    ("warning", "😴 Fatigue — declining focus trend detected."),
                "Mixed":      ("info",    "↔ Mixed — no dominant pattern found."),
                "Unknown":    ("neutral", "— Not enough data to classify."),
            }
            kind, text = type_alert.get(session_type, ("neutral", session_type))
            alert(text, kind)
            alert(f"Best focus period: {best_focus_period(selected_windows)}", "info")
            trend_kind = ("success" if trend_val == "Improving"
                          else "warning" if trend_val == "Declining" else "info")
            alert(f"Session trend: {trend_val}", trend_kind)

        with col_right:
            section_title("Personal Comparison")
            rolling_avg = profile.get("rolling_avg_focus_score")
            if avg_focus_val is not None and rolling_avg is not None:
                try:
                    rolling_avg_f = float(rolling_avg)
                    diff = avg_focus_val - rolling_avg_f
                    if diff > 5:
                        alert("▲ Above your rolling average this session.", "success")
                    elif diff < -5:
                        alert("▼ Below your rolling average this session.", "warning")
                    else:
                        alert("≈ Consistent with your rolling average.", "info")
                    comparison_bars([
                        ("This session", avg_focus_val,  100, COLOR_PRIMARY),
                        ("Rolling avg",  rolling_avg_f,  100, COLOR_ACCENT),
                    ])
                except (ValueError, TypeError):
                    alert("Rolling average unavailable for comparison.", "neutral")
            else:
                alert("Not enough data for personal comparison yet.", "neutral")


# ════════════════════════════════════════════════════════════════════════════
# PROGRESS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Progress":
    page_header("TRENDS", "Progress", "Focus performance and consistency across sessions.")

    section_title("Overview")
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Total sessions",  fmt(evaluation.get("sessions_recorded"), 0), accent=True)
    with c2: metric_card("Consistency std", fmt(evaluation.get("avg_focus_score_consistency_std")))
    with c3: metric_card("Consistency CV",  f"{fmt(evaluation.get('avg_focus_score_consistency_cv'))}%")

    section_title("Avg Focus Over Time")
    plot_session_progress(session_df)

    section_title("Time-of-Day Analysis")
    if bucket_avg is not None and best_tod_bucket is not None:
        col_chart, col_info = st.columns([2, 1])
        with col_chart:
            plot_tod_bars(bucket_avg, best_tod_bucket)
        with col_info:
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            alert(f"You perform best in the <strong>{best_tod_bucket}</strong>.", "success")
            icons = {"Morning": "🌅", "Afternoon": "☀️", "Evening": "🌙"}
            for bucket, val in bucket_avg.items():
                st.markdown(
                    f"<div style='font-size:12px;color:#94a3b8;padding:3px 0;"
                    f"font-family:IBM Plex Mono,monospace;'>"
                    f"{icons.get(bucket, '')} {bucket}: <strong style='color:#e2e8f0'>{val:.1f}</strong></div>",
                    unsafe_allow_html=True,
                )
    else:
        alert("Not enough session data with timestamps for time-of-day analysis.", "neutral")

    if not session_df.empty:
        section_title("Session History")
        display_cols = [c for c in [
            "session_id", "session_start_time", "session_duration_min",
            "avg_focus_score", "peak_focus_score", "decline_onset_min",
            "break_count", "self_report_focus",
        ] if c in session_df.columns]
        st.dataframe(
            session_df[display_cols].tail(20).reset_index(drop=True),
            width='stretch', hide_index=True,
        )


# ════════════════════════════════════════════════════════════════════════════
# INSIGHTS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Insights":
    page_header("INTELLIGENCE", "Insights", "Automatically generated observations from your focus sessions.")

    insights = generate_insights(
        selected_windows, session_df,
        best_tod_bucket=best_tod_bucket,
        session_type=session_type,
    )

    section_title("Session Observations")
    insight_list(insights)

    section_title("Evaluation Summary")
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Self-report sessions", fmt(evaluation.get("sessions_with_self_reports"), 0))
    with c2: metric_card("Correlation",          fmt(evaluation.get("self_report_focus_correlation")))
    with c3: metric_card("Sessions recorded",    fmt(evaluation.get("sessions_recorded"), 0))

    with st.expander("↓ Raw evaluation JSON"):
        st.json(evaluation)


# ════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ════════════════════════════════════════════════════════════════════════════
elif page == "Model Comparison":
    page_header("MODELS", "Model Comparison",
                "Compare Random Forest and LSTM focus predictions side by side.")

    if lstm_df.empty:
        alert("No LSTM predictions found. Run lstm_experiment.py to generate predictions.", "neutral")
    else:
        # Sessions that have LSTM predictions
        lstm_sessions = sorted(lstm_df["session_id"].dropna().unique().tolist())

        # If the globally selected session has no LSTM data, let user pick one that does
        compare_session = selected_session
        if compare_session not in [None, "All Sessions"] and compare_session not in lstm_sessions:
            alert(
                f"Session **{compare_session}** has no LSTM predictions (fewer than 5 windows). "
                "Select a session below or choose All Sessions.",
                "warning",
            )
            compare_session = st.selectbox(
                "Session with LSTM data",
                ["All Sessions"] + lstm_sessions,
                index=0,
            )

        compare_windows = session_windows(window_df, compare_session)

        rf_cols = ["session_id", "window_start_ts", "focus_score"]
        rf_subset = (
            compare_windows[rf_cols].copy()
            if all(c in compare_windows.columns for c in rf_cols)
            else pd.DataFrame()
        )

        if rf_subset.empty:
            alert("No Random Forest predictions available for the selected session.", "warning")
        else:
            rf_subset["window_start_ts"] = pd.to_numeric(
                rf_subset["window_start_ts"], errors="coerce"
            ).round(2)

            lstm_merge = lstm_df.copy()
            lstm_merge["window_start_ts"] = pd.to_numeric(
                lstm_merge["window_start_ts"], errors="coerce"
            ).round(2)
            lstm_merge["lstm_focus_score"] = pd.to_numeric(
                lstm_merge["lstm_focus_score"], errors="coerce"
            )

            merged = rf_subset.merge(
                lstm_merge[["session_id", "window_start_ts", "lstm_focus_score"]],
                on=["session_id", "window_start_ts"],
                how="inner",
            )

            if merged.empty:
                alert("No matching windows found between RF and LSTM predictions.", "warning")
            else:
                merged = merged.dropna(subset=["focus_score", "lstm_focus_score"])
                merged = merged.sort_values("window_start_ts")
                merged["elapsed_min"] = (
                    (merged["window_start_ts"] - merged["window_start_ts"].min()) / 60.0
                )

                # ── Prepare self-report overlay ──────────────────────────────
                sr = pd.DataFrame()
                sr_points = pd.DataFrame()

                if not self_reports_df.empty and "submitted_at_ts" in self_reports_df.columns:
                    sr = self_reports_df.copy()
                    sr["submitted_at_ts"] = pd.to_numeric(sr["submitted_at_ts"], errors="coerce")
                    sr["self_report_focus"] = pd.to_numeric(sr["self_report_focus"], errors="coerce")
                    sr = sr.dropna(subset=["submitted_at_ts", "self_report_focus"])

                    if compare_session not in [None, "All Sessions"]:
                        sr = sr[sr["session_id"] == compare_session]

                    if not sr.empty:
                        ts_min = merged["window_start_ts"].min()
                        sr = sr.copy()
                        sr["elapsed_min"] = (sr["submitted_at_ts"] - ts_min) / 60.0
                        sr["self_report_score_100"] = sr["self_report_focus"] * 20.0
                        sr_points = sr[["elapsed_min", "self_report_score_100"]].copy()

                # ── Comparison Plot ──────────────────────────────────────────
                section_title("Prediction Comparison")
                plot_model_comparison(
                    merged, sr_points if not sr_points.empty else None
                )

                # ── MAE Metrics ──────────────────────────────────────────────
                section_title("Accuracy (MAE vs Self Reports)")

                if sr.empty:
                    alert(
                        "Self-report data not available for MAE calculation.",
                        "neutral",
                    )
                else:
                    mae_records = []
                    for _, report in sr.iterrows():
                        ts = report["submitted_at_ts"]
                        idx = (merged["window_start_ts"] - ts).abs().idxmin()
                        nearest = merged.loc[idx]
                        target = report["self_report_focus"] * 20.0
                        mae_records.append({
                            "rf_error": abs(nearest["focus_score"] - target),
                            "lstm_error": abs(nearest["lstm_focus_score"] - target),
                        })

                    if mae_records:
                        err_df = pd.DataFrame(mae_records)
                        mae_rf = err_df["rf_error"].mean()
                        mae_lstm = err_df["lstm_error"].mean()

                        c1, c2 = st.columns(2)
                        with c1:
                            metric_card(
                                "Random Forest MAE", f"{mae_rf:.1f}",
                                delta_text="lower is better",
                                delta_type="flat", accent=True,
                            )
                        with c2:
                            metric_card(
                                "LSTM MAE", f"{mae_lstm:.1f}",
                                delta_text="lower is better",
                                delta_type="flat",
                            )

                        if mae_lstm < mae_rf:
                            alert(
                                "LSTM has a lower MAE \u2014 it may be tracking your "
                                "subjective focus more accurately.",
                                "success",
                            )
                        elif mae_rf < mae_lstm:
                            alert(
                                "Random Forest has a lower MAE \u2014 it is currently "
                                "more accurate.",
                                "success",
                            )
                        else:
                            alert("Both models have equal MAE.", "info")
                    else:
                        alert(
                            "Could not match self-reports to prediction windows.",
                            "neutral",
                        )

                # ── Raw Data ────────────────────────────────────────────────
                with st.expander("\u2193 Raw comparison data"):
                    display_cols = [
                        "session_id", "elapsed_min",
                        "focus_score", "lstm_focus_score",
                    ]
                    st.dataframe(
                        merged[display_cols].reset_index(drop=True),
                        width='stretch', hide_index=True,
                    )


# ════════════════════════════════════════════════════════════════════════════
# PROFILE
# ════════════════════════════════════════════════════════════════════════════
elif page == "Profile":
    page_header("SYSTEM", "Profile", "Personalized session history and model diagnostics.")

    section_title("Summary")
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Sessions completed", fmt(profile.get("sessions_completed"), 0), accent=True)
    with c2: metric_card("Rolling avg focus",  fmt(profile.get("rolling_avg_focus_score")))
    with c3: metric_card("Break threshold",    fmt(profile.get("personalized_break_threshold")))

    section_title("Model Feature Importance")
    plot_feature_importance(model_bundle)

    with st.expander("↓ Raw profile JSON"):
        st.json(profile)