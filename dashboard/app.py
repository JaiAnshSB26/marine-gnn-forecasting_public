"""
Maritime Trajectory Prediction Dashboard
=========================================
Interactive Streamlit app for visualising LSTM, CNN, and Kinematic
trajectory predictions on the Aegean Sea vessel dataset.

Run with:
    streamlit run dashboard/app.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go
import streamlit as st

# ── Project imports ────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.models.lstm_seq2seq import LSTMSeq2Seq
from src.models.cnn_baseline import CNNSeq2Seq
from src.models.kinematic_baseline import KinematicBaseline
from src.models.gcn_collision import CollisionGCN
from src.utils_geo import haversine_distance

# ══════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Maritime Trajectory Prediction",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        border: 1px solid #2d3250;
    }
    .metric-value { font-size: 2em; font-weight: bold; }
    .metric-label { font-size: 0.85em; color: #888; margin-top: 4px; }
    .metric-kin   { color: #2ecc71; }
    .metric-lstm  { color: #3498db; }
    .metric-cnn   { color: #e74c3c; }
    .metric-gcn   { color: #9b59b6; }
    .risk-safe     { color: #2ecc71; }
    .risk-warning  { color: #f39c12; }
    .risk-high     { color: #e74c3c; }
    .stSelectbox label, .stSlider label { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
# Data & Model loading (cached)
# ══════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading models…")
def load_models(horizon: int = 6):
    """Load all three prediction models. Cached after first load."""

    # ── LSTM Seq2Seq ────────────────────────────────────────────────
    lstm = LSTMSeq2Seq(
        input_size=7, hidden_size=64, num_layers=2,
        output_size=5, dropout=0.1, horizon=horizon
    )
    ckpt = torch.load(
        os.path.join(ROOT, "checkpoints", "seq2seq_h6_best.pt"),
        map_location="cpu", weights_only=False
    )
    lstm.load_state_dict(ckpt["model_state_dict"])
    lstm.eval()

    # ── CNN Seq2Seq ─────────────────────────────────────────────────
    cnn = CNNSeq2Seq(
        input_size=7, hidden_channels=64,
        output_size=5, seq_len=10, horizon=horizon
    )
    ckpt_cnn = torch.load(
        os.path.join(ROOT, "checkpoints", "cnn_h6_best.pt"),
        map_location="cpu", weights_only=False
    )
    cnn.load_state_dict(ckpt_cnn["model_state_dict"])
    cnn.eval()

    return lstm, cnn


@st.cache_resource(show_spinner="Loading GCN model…")
def load_gcn_model():
    """Load the CollisionGCN. Cached after first load."""
    gcn = CollisionGCN(
        node_feat_dim=11,
        hidden_dim=64,
        num_gcn_layers=3,
        dropout=0.3,
    )
    ckpt = torch.load(
        os.path.join(ROOT, "checkpoints", "gcn_collision_best.pt"),
        map_location="cpu", weights_only=False
    )
    gcn.load_state_dict(ckpt["model_state_dict"])
    gcn.eval()
    return gcn


@st.cache_data(show_spinner="Loading collision graphs…")
def load_collision_graphs():
    """Load pre-built test collision graphs. Cached after first load."""
    graphs = torch.load(
        os.path.join(ROOT, "data", "processed", "collision_graphs", "test_graphs.pt"),
        map_location="cpu", weights_only=False
    )
    # Build index: vessel_id -> list of graph indices
    vessel_to_graph_idx: dict[int, list[int]] = {}
    for i, g in enumerate(graphs):
        for vid in g["pair"]:
            vessel_to_graph_idx.setdefault(vid, []).append(i)
    return graphs, vessel_to_graph_idx


@st.cache_data(show_spinner="Loading test data…")
def load_test_data():
    """Load test windows, targets, vessel IDs and norm stats. Cached."""
    proc = os.path.join(ROOT, "data", "processed")
    X = np.load(os.path.join(proc, "X_test_multistep_h6.npy"))
    y = np.load(os.path.join(proc, "y_test_multistep_h6.npy"))
    ids = np.load(os.path.join(proc, "vessel_ids_test_multistep_h6.npy"))

    with open(os.path.join(proc, "metadata_multistep_h6.json")) as f:
        meta = json.load(f)

    return X, y, ids, meta["norm_stats"]


@st.cache_data(show_spinner="Loading raw positions…")
def load_raw():
    """Load raw vessel positions for the full track display."""
    return pd.read_csv(
        os.path.join(ROOT, "data", "raw", "vessel_positions.csv")
    )


# ══════════════════════════════════════════════════════════════════════
# Prediction helpers
# ══════════════════════════════════════════════════════════════════════

def denorm(arr_norm, mean, std):
    return arr_norm * std + mean


def predict_kinematic(X_win: np.ndarray, norm_stats: dict, horizon: int) -> np.ndarray:
    km = KinematicBaseline(norm_stats)
    return km.predict_multistep(X_win[np.newaxis], horizon=horizon)[0]  # (H, 5)


def predict_lstm(lstm_model, X_win: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        t = torch.FloatTensor(X_win).unsqueeze(0)
        return lstm_model(t).squeeze(0).numpy()  # (H, 5)


def predict_cnn(cnn_model, X_win: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        t = torch.FloatTensor(X_win).unsqueeze(0)
        return cnn_model(t).squeeze(0).numpy()  # (H, 5)


def extract_positions(arr: np.ndarray, norm_stats: dict) -> tuple:
    """Denorm lat/lon from a (steps, 5) target/prediction array."""
    lon = denorm(arr[:, 0], norm_stats["lon"][0], norm_stats["lon"][1])
    lat = denorm(arr[:, 1], norm_stats["lat"][0], norm_stats["lat"][1])
    return lon, lat


def extract_input_positions(X_win: np.ndarray, norm_stats: dict) -> tuple:
    """Denorm lat/lon from input window (seq_len, 7)."""
    lon = denorm(X_win[:, 0], norm_stats["lon"][0], norm_stats["lon"][1])
    lat = denorm(X_win[:, 1], norm_stats["lat"][0], norm_stats["lat"][1])
    return lon, lat


def compute_gcn_risk(gcn_model, graphs, graph_indices: list[int]) -> list[dict]:
    """
    Run GCN inference on a set of graphs and return per-graph results.
    Returns list of dicts with keys: pair, graph_prob, graph_label, future_min_dist_m
    """
    results = []
    with torch.no_grad():
        for idx in graph_indices:
            g = graphs[idx]
            node_feats = g["node_features"]          # (N, 11)
            a_hat      = g["A_hat"]                  # (N, N)
            _, graph_logit = gcn_model(node_feats, a_hat)
            prob = float(torch.sigmoid(graph_logit).item())
            future_dists = g.get("future_distances", None)
            min_future_m = float(np.min(future_dists)) if future_dists is not None else None
            results.append({
                "pair":          g["pair"],
                "graph_prob":    prob,
                "graph_label":   int(g["graph_label"].item()),
                "min_future_m":  min_future_m,
            })
    # Sort by risk descending
    results.sort(key=lambda r: r["graph_prob"], reverse=True)
    return results


def ade_fde(pred: np.ndarray, true: np.ndarray, norm_stats: dict) -> tuple[float, float]:
    """Compute ADE and FDE in meters for a single window."""
    p_lon, p_lat = extract_positions(pred, norm_stats)
    t_lon, t_lat = extract_positions(true, norm_stats)
    errs = haversine_distance(p_lon, p_lat, t_lon, t_lat)
    return float(errs.mean()), float(errs[-1])


# ══════════════════════════════════════════════════════════════════════
# Map builder
# ══════════════════════════════════════════════════════════════════════

COLOURS = {
    "input":     "#a0a0a0",
    "true":      "#2ecc71",
    "kinematic": "#f39c12",
    "lstm":      "#3498db",
    "cnn":       "#e74c3c",
}

DASH = {
    "input":     "solid",
    "true":      "solid",
    "kinematic": "dot",
    "lstm":      "dash",
    "cnn":       "dashdot",
}


def build_map(
    in_lon, in_lat,
    true_lon, true_lat,
    kin_lon, kin_lat,
    lstm_lon, lstm_lat,
    cnn_lon, cnn_lat,
    show_cnn: bool = True,
    show_raw_track: pd.DataFrame = None,
):
    """Build an interactive Plotly map trace showing all trajectories."""

    fig = go.Figure()

    # ── Raw full track (faint) ─────────────────────────────────────
    if show_raw_track is not None and len(show_raw_track) > 0:
        fig.add_trace(go.Scattermap(
            lon=show_raw_track["lon"].tolist(),
            lat=show_raw_track["lat"].tolist(),
            mode="lines",
            line=dict(width=1, color="rgba(255,255,255,0.15)"),
            name="Full track",
            hoverinfo="skip",
        ))

    # ── Input window ────────────────────────────────────────────────
    fig.add_trace(go.Scattermap(
        lon=in_lon.tolist(), lat=in_lat.tolist(),
        mode="lines+markers",
        line=dict(width=2, color=COLOURS["input"]),
        marker=dict(size=5, color=COLOURS["input"]),
        name="Observed (input)",
    ))
    # First and last markers
    fig.add_trace(go.Scattermap(
        lon=[in_lon[0], in_lon[-1]], lat=[in_lat[0], in_lat[-1]],
        mode="markers",
        marker=dict(size=10, color=["#666", "#ddd"], symbol=["circle", "circle"]),
        name="Input start/end",
        showlegend=False,
    ))

    # ── Ground truth ────────────────────────────────────────────────
    join_lon = np.concatenate([[in_lon[-1]], true_lon])
    join_lat = np.concatenate([[in_lat[-1]], true_lat])
    fig.add_trace(go.Scattermap(
        lon=join_lon.tolist(), lat=join_lat.tolist(),
        mode="lines+markers",
        line=dict(width=3, color=COLOURS["true"]),
        marker=dict(size=7, color=COLOURS["true"]),
        name="Ground truth",
    ))

    # ── Kinematic ───────────────────────────────────────────────────
    join_k = np.concatenate([[in_lon[-1]], kin_lon])
    join_kl = np.concatenate([[in_lat[-1]], kin_lat])
    fig.add_trace(go.Scattermap(
        lon=join_k.tolist(), lat=join_kl.tolist(),
        mode="lines+markers",
        line=dict(width=2, color=COLOURS["kinematic"]),
        marker=dict(size=6, color=COLOURS["kinematic"], symbol="circle"),
        name="Kinematic",
    ))

    # ── LSTM ────────────────────────────────────────────────────────
    join_ll = np.concatenate([[in_lon[-1]], lstm_lon])
    join_lll = np.concatenate([[in_lat[-1]], lstm_lat])
    fig.add_trace(go.Scattermap(
        lon=join_ll.tolist(), lat=join_lll.tolist(),
        mode="lines+markers",
        line=dict(width=2, color=COLOURS["lstm"]),
        marker=dict(size=6, color=COLOURS["lstm"], symbol="circle"),
        name="LSTM Seq2Seq",
    ))

    # ── CNN ─────────────────────────────────────────────────────────
    if show_cnn:
        join_cl = np.concatenate([[in_lon[-1]], cnn_lon])
        join_cll = np.concatenate([[in_lat[-1]], cnn_lat])
        fig.add_trace(go.Scattermap(
            lon=join_cl.tolist(), lat=join_cll.tolist(),
            mode="lines+markers",
            line=dict(width=2, color=COLOURS["cnn"]),
            marker=dict(size=6, color=COLOURS["cnn"], symbol="circle"),
            name="CNN Seq2Seq",
        ))

    # ── Map layout ──────────────────────────────────────────────────
    centre_lon = float(np.mean(np.concatenate([in_lon, true_lon])))
    centre_lat = float(np.mean(np.concatenate([in_lat, true_lat])))

    fig.update_layout(
        map=dict(
            style="carto-darkmatter",
            center=dict(lon=centre_lon, lat=centre_lat),
            zoom=9,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=520,
        legend=dict(
            bgcolor="rgba(20,22,30,0.85)",
            bordercolor="#333",
            borderwidth=1,
            font=dict(color="white", size=12),
            x=0.01, y=0.99,
            xanchor="left", yanchor="top",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ══════════════════════════════════════════════════════════════════════
# Error-by-step chart
# ══════════════════════════════════════════════════════════════════════

def build_error_chart(
    y_win, kin_pred, lstm_pred, cnn_pred,
    norm_stats, show_cnn
):
    steps = list(range(1, 7))
    def step_errors(pred):
        p_lon, p_lat = extract_positions(pred, norm_stats)
        t_lon, t_lat = extract_positions(y_win, norm_stats)
        return haversine_distance(p_lon, p_lat, t_lon, t_lat).tolist()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=steps, y=step_errors(kin_pred),
        mode="lines+markers", name="Kinematic",
        line=dict(color=COLOURS["kinematic"], width=2),
        marker=dict(size=8),
    ))
    fig.add_trace(go.Scatter(
        x=steps, y=step_errors(lstm_pred),
        mode="lines+markers", name="LSTM",
        line=dict(color=COLOURS["lstm"], width=2),
        marker=dict(size=8),
    ))
    if show_cnn:
        fig.add_trace(go.Scatter(
            x=steps, y=step_errors(cnn_pred),
            mode="lines+markers", name="CNN",
            line=dict(color=COLOURS["cnn"], width=2),
            marker=dict(size=8),
        ))
    fig.update_layout(
        xaxis_title="Prediction Step",
        yaxis_title="Position Error (m)",
        xaxis=dict(tickvals=steps),
        height=300,
        margin=dict(l=40, r=20, t=20, b=40),
        legend=dict(
            bgcolor="rgba(20,22,30,0.85)",
            bordercolor="#333",
            font=dict(color="white"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,17,23,0.5)",
        font=dict(color="#ccc"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════
# Main app
# ══════════════════════════════════════════════════════════════════════

def main():
    # ── Load data & models ─────────────────────────────────────────
    X_test, y_test, vessel_ids, norm_stats = load_test_data()
    lstm_model, cnn_model = load_models(horizon=6)
    gcn_model = load_gcn_model()
    collision_graphs, vessel_to_graph_idx = load_collision_graphs()
    raw_df = load_raw()

    # ── Sidebar ────────────────────────────────────────────────────
    with st.sidebar:
        st.image(
            "https://img.icons8.com/ios-filled/80/3498db/ship.png",
            width=60,
        )
        st.title("⚓ Maritime Trajectory\nPrediction")
        st.markdown("---")

        unique_ids = sorted(np.unique(vessel_ids).tolist())
        selected_vessel = st.selectbox(
            "Select Vessel ID",
            options=unique_ids,
            format_func=lambda x: f"Vessel {x}",
        )

        # Windows for this vessel
        vessel_mask = vessel_ids == selected_vessel
        window_indices = np.where(vessel_mask)[0]
        n_windows = len(window_indices)

        window_num = st.slider(
            f"Prediction Window (1 – {n_windows})",
            min_value=1, max_value=n_windows, value=1,
        )
        win_idx = window_indices[window_num - 1]

        st.markdown("---")
        st.subheader("Display Options")
        show_cnn = st.checkbox("Show CNN Seq2Seq", value=True)
        show_raw = st.checkbox("Show full vessel track", value=True)

        st.markdown("---")
        st.markdown("**Legend**")
        st.markdown("🔵 LSTM Seq2Seq")
        st.markdown("🟠 Kinematic")
        st.markdown("🔴 CNN Seq2Seq")
        st.markdown("🟢 Ground Truth")
        st.markdown("⚫ Observed Input")
        st.markdown("🟣 GCN Risk (sidebar)")

        st.markdown("---")
        st.caption("Aegean Sea AIS Dataset · H = 6 steps · seq_len = 10")

    # ── Header ─────────────────────────────────────────────────────
    st.markdown(
        f"## 🚢 Vessel **{selected_vessel}** · Window {window_num}/{n_windows}"
    )

    # ── Get window data ─────────────────────────────────────────────
    X_win = X_test[win_idx]    # (10, 7)
    y_win = y_test[win_idx]    # (6, 5)

    # ── Run predictions ─────────────────────────────────────────────
    kin_pred  = predict_kinematic(X_win, norm_stats, horizon=6)
    lstm_pred = predict_lstm(lstm_model, X_win)
    cnn_pred  = predict_cnn(cnn_model, X_win)

    # ── Compute metrics ─────────────────────────────────────────────
    kin_ade,  kin_fde  = ade_fde(kin_pred,  y_win, norm_stats)
    lstm_ade, lstm_fde = ade_fde(lstm_pred, y_win, norm_stats)
    cnn_ade,  cnn_fde  = ade_fde(cnn_pred,  y_win, norm_stats)

    # ── Denorm positions ────────────────────────────────────────────
    in_lon,   in_lat   = extract_input_positions(X_win, norm_stats)
    true_lon, true_lat = extract_positions(y_win, norm_stats)
    kin_lon,  kin_lat  = extract_positions(kin_pred, norm_stats)
    lstm_lon, lstm_lat = extract_positions(lstm_pred, norm_stats)
    cnn_lon,  cnn_lat  = extract_positions(cnn_pred, norm_stats)

    # ── Full raw track for this vessel ──────────────────────────────
    raw_track = None
    if show_raw:
        raw_track = raw_df[raw_df["vessel_id"] == selected_vessel].sort_values("t")

    # ── Metrics strip ───────────────────────────────────────────────
    col_k, col_l, col_c = st.columns(3)

    with col_k:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value metric-kin'>{kin_ade:,.0f} m</div>
            <div class='metric-label'>🟠 Kinematic ADE</div>
            <div class='metric-value metric-kin' style='font-size:1.2em;margin-top:8px'>{kin_fde:,.0f} m</div>
            <div class='metric-label'>FDE</div>
        </div>
        """, unsafe_allow_html=True)

    with col_l:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value metric-lstm'>{lstm_ade:,.0f} m</div>
            <div class='metric-label'>🔵 LSTM Seq2Seq ADE</div>
            <div class='metric-value metric-lstm' style='font-size:1.2em;margin-top:8px'>{lstm_fde:,.0f} m</div>
            <div class='metric-label'>FDE</div>
        </div>
        """, unsafe_allow_html=True)

    with col_c:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value metric-cnn'>{cnn_ade:,.0f} m</div>
            <div class='metric-label'>🔴 CNN Seq2Seq ADE</div>
            <div class='metric-value metric-cnn' style='font-size:1.2em;margin-top:8px'>{cnn_fde:,.0f} m</div>
            <div class='metric-label'>FDE</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Map + error chart layout ─────────────────────────────────────
    map_col, chart_col = st.columns([3, 2])

    with map_col:
        st.subheader("Trajectory Map")
        fig_map = build_map(
            in_lon, in_lat,
            true_lon, true_lat,
            kin_lon, kin_lat,
            lstm_lon, lstm_lat,
            cnn_lon, cnn_lat,
            show_cnn=show_cnn,
            show_raw_track=raw_track,
        )
        st.plotly_chart(fig_map, use_container_width=False, width=None)

    with chart_col:
        st.subheader("Error by Horizon Step")
        fig_err = build_error_chart(
            y_win, kin_pred, lstm_pred, cnn_pred,
            norm_stats, show_cnn
        )
        st.plotly_chart(fig_err, use_container_width=False, width=None)

        # ── Numeric step-by-step table ───────────────────────────────
        st.subheader("Position Error (m)")
        step_rows = []
        for h in range(6):
            p_k_lon = kin_lon[h];   p_k_lat = kin_lat[h]
            p_l_lon = lstm_lon[h];  p_l_lat = lstm_lat[h]
            p_c_lon = cnn_lon[h];   p_c_lat = cnn_lat[h]
            t_lon_h = true_lon[h];  t_lat_h = true_lat[h]
            step_rows.append({
                "Step": h + 1,
                "Kinematic": f"{haversine_distance(p_k_lon, p_k_lat, t_lon_h, t_lat_h):,.0f}",
                "LSTM":      f"{haversine_distance(p_l_lon, p_l_lat, t_lon_h, t_lat_h):,.0f}",
                "CNN":       f"{haversine_distance(p_c_lon, p_c_lat, t_lon_h, t_lat_h):,.0f}",
            })
        st.dataframe(
            pd.DataFrame(step_rows).set_index("Step"),
            use_container_width=False,
        )

    # ── Expandable data panel ────────────────────────────────────────
    with st.expander("Raw prediction coordinates"):
        tab_in, tab_true, tab_kin, tab_lstm, tab_cnn = st.tabs(
            ["Input", "Ground Truth", "Kinematic", "LSTM", "CNN"]
        )

        def pos_df(lons, lats, label):
            return pd.DataFrame({
                "Step": range(1, len(lons) + 1),
                "Longitude": lons.round(5),
                "Latitude": lats.round(5),
            }).set_index("Step")

        with tab_in:
            st.dataframe(pos_df(in_lon, in_lat, "Input"))
        with tab_true:
            st.dataframe(pos_df(true_lon, true_lat, "GT"))
        with tab_kin:
            st.dataframe(pos_df(kin_lon, kin_lat, "Kinematic"))
        with tab_lstm:
            st.dataframe(pos_df(lstm_lon, lstm_lat, "LSTM"))
        with tab_cnn:
            st.dataframe(pos_df(cnn_lon, cnn_lat, "CNN"))

    # ── GCN Collision Risk Panel ─────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🟣 GCN Collision Risk Assessment")

    gcn_graph_indices = vessel_to_graph_idx.get(int(selected_vessel), [])

    if gcn_graph_indices:
        gcn_results = compute_gcn_risk(gcn_model, collision_graphs, gcn_graph_indices)
        max_prob    = gcn_results[0]["graph_prob"]
        avg_prob    = float(np.mean([r["graph_prob"] for r in gcn_results]))

        # Risk label
        if max_prob >= 0.70:
            risk_label = "HIGH RISK"
            risk_class = "risk-high"
            risk_icon  = "🔴"
        elif max_prob >= 0.45:
            risk_label = "WARNING"
            risk_class = "risk-warning"
            risk_icon  = "🟠"
        else:
            risk_label = "SAFE"
            risk_class = "risk-safe"
            risk_icon  = "🟢"

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value {risk_class}'>{risk_icon} {risk_label}</div>
                <div class='metric-label'>Overall Risk Level</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value metric-gcn'>{max_prob:.1%}</div>
                <div class='metric-label'>Peak Collision Probability</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value metric-gcn'>{len(gcn_results)}</div>
                <div class='metric-label'>Proximity Events Found</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Table of proximity events
        rows = []
        for r in gcn_results:
            partner = [v for v in r["pair"] if v != selected_vessel]
            partner_str = str(partner[0]) if partner else "?"
            true_label = "Collision" if r["graph_label"] == 1 else "Safe"
            pred_label = "Collision" if r["graph_prob"] >= 0.5 else "Safe"
            min_d = f"{r['min_future_m']:.0f} m" if r["min_future_m"] is not None else "—"
            rows.append({
                "Partner Vessel": partner_str,
                "GCN Probability": f"{r['graph_prob']:.3f}",
                "Prediction": pred_label,
                "True Label": true_label,
                "Min Future Dist.": min_d,
            })

        st.dataframe(
            pd.DataFrame(rows).set_index("Partner Vessel"),
            use_container_width=False,
        )
        st.caption(
            "GCN predicts collision risk for each proximity event "
            "involving this vessel. Threshold = 0.50. "
            f"Model AUC = 0.72 on 648 test graphs."
        )
    else:
        st.info(
            f"Vessel {selected_vessel} has no proximity events in the collision "
            "test set. Showing overall GCN test performance below."
        )
        gcn_summary = pd.DataFrame([
            {"Metric": "Graph AUC",             "Value": "0.720"},
            {"Metric": "Graph F1",              "Value": "0.605"},
            {"Metric": "Graph Recall",          "Value": "0.782"},
            {"Metric": "Graph Precision",       "Value": "0.493"},
            {"Metric": "Node Accuracy",         "Value": "0.666"},
            {"Metric": "Node F1 (weighted)",    "Value": "0.583"},
            {"Metric": "Test Graphs",           "Value": "648"},
            {"Metric": "Graph Homophily",       "Value": "0.970"},
        ]).set_index("Metric")
        st.dataframe(gcn_summary, use_container_width=False)
        st.caption(
            "Graph homophily = 0.97 means ~97% of edges connect identically-labelled "
            "nodes, limiting GCN message-passing benefit. AUC = 0.72 is still above "
            "random and useful as an early-warning layer."
        )

    # ── Overall stats footer ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Overall Test Set Performance")
    overall = pd.DataFrame([
        {"Model": "🟠 Kinematic",   "ADE (m)": "3,157", "FDE (m)": "5,300",
         "Step 1 (m)": "1,056", "Step 6 (m)": "5,300"},
        {"Model": "🔵 LSTM Seq2Seq","ADE (m)": "3,264", "FDE (m)": "3,858",
         "Step 1 (m)": "2,828", "Step 6 (m)": "3,858"},
        {"Model": "🔴 CNN Seq2Seq", "ADE (m)": "6,377", "FDE (m)": "6,583",
         "Step 1 (m)": "6,230", "Step 6 (m)": "6,583"},
    ]).set_index("Model")
    st.dataframe(overall, use_container_width=False)

    st.caption(
        "Dataset: 474 vessels · Aegean Sea · 28,069 observations · "
        "Train/Val/Test split by vessel (70/15/15)"
    )


if __name__ == "__main__":
    main()
