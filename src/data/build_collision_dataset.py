"""
Build collision-prediction graph dataset from raw vessel trajectories.

Pipeline:
1. Load raw vessel positions and proximity events
2. Identify vessel pairs and time-align their trajectories
3. Use pretrained LSTM Seq2Seq to predict future trajectories (→ virtual nodes)
4. Construct graphs: observed + predicted nodes for both vessels
5. Label nodes by inter-vessel distance (safe / warning / collision)
6. Save dataset as .pt files for GCN training

Supervisor guidance (Prof. Buscaldi):
- Partial paths: observe k nodes, predict remaining with LSTM
- Virtual nodes: LSTM-predicted future positions
- Graph nodes: observed + virtual for both vessels
- Labels: per-node collision risk + graph-level binary collision

Run with: python -m src.data.build_collision_dataset
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm

# Project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.lstm_seq2seq import create_seq2seq_model
from src.models.gcn_collision import build_adjacency_matrix, compute_normalized_adjacency

# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════

EARTH_RADIUS_M = 6_371_000
COLLISION_DIST_M = 2000    # ≈ 1.08 nautical miles → collision
WARNING_DIST_M = 5000      # ≈ 2.70 nautical miles → warning zone
SEQ_LEN = 10               # LSTM input sequence length
HORIZON = 6                # LSTM prediction horizon
RESAMPLE_INTERVAL_S = 120  # 2-minute resampling interval

FEATURE_ORDER = ['lon', 'lat', 'speed', 'sin_course', 'cos_course',
                 'sin_heading', 'cos_heading']  # 7 features for LSTM
TARGET_ORDER = ['lon', 'lat', 'speed', 'sin_course', 'cos_course']  # 5 outputs

NODE_FEAT_DIM = 11  # lon, lat, speed, sin_c, cos_c, is_virtual, vessel_id, time_norm, dist_norm, rel_lon, rel_lat


# ═══════════════════════════════════════════════════════════════════════
# Geo utilities
# ═══════════════════════════════════════════════════════════════════════

def haversine_distance(lon1, lat1, lon2, lat2):
    """Compute haversine distance in meters (inputs in degrees)."""
    lon1_r, lat1_r = np.radians(lon1), np.radians(lat1)
    lon2_r, lat2_r = np.radians(lon2), np.radians(lat2)
    dlon = lon2_r - lon1_r
    dlat = lat2_r - lat1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return EARTH_RADIUS_M * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ═══════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════

def load_raw_data(raw_dir: str = 'data/raw'):
    """Load raw CSV files."""
    pos_df = pd.read_csv(os.path.join(raw_dir, 'vessel_positions.csv'))
    prox_df = pd.read_csv(os.path.join(raw_dir, 'simulated_vessel_proximity_events.csv'))
    print(f"Loaded {len(pos_df):,} positions, {len(prox_df):,} proximity events")
    return pos_df, prox_df


def load_norm_stats(processed_dir: str = 'data/processed') -> Dict:
    """Load normalization statistics from metadata."""
    meta_path = os.path.join(processed_dir, f'metadata_multistep_h{HORIZON}.json')
    with open(meta_path, 'r') as f:
        metadata = json.load(f)
    return metadata['norm_stats']


def load_pretrained_lstm(checkpoint_path: str, device: str = 'cpu') -> torch.nn.Module:
    """Load pretrained LSTM Seq2Seq model."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Get model params from checkpoint
    args = checkpoint.get('args', {})
    model = create_seq2seq_model(
        input_size=args.get('input_size', 7),
        hidden_size=args.get('hidden_size', 64),
        num_layers=args.get('num_layers', 2),
        output_size=args.get('output_size', 5),
        dropout=args.get('dropout', 0.1),
        horizon=args.get('horizon', HORIZON)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.to(device)
    print(f"Loaded LSTM from {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")
    return model


# ═══════════════════════════════════════════════════════════════════════
# Vessel pair extraction and trajectory alignment
# ═══════════════════════════════════════════════════════════════════════

def identify_vessel_pairs(prox_df: pd.DataFrame) -> List[Tuple[int, int]]:
    """Extract unique vessel pairs from proximity events."""
    pairs = prox_df[['vessel_id1', 'vessel_id2']].drop_duplicates()
    pair_list = list(pairs.itertuples(index=False, name=None))
    print(f"Found {len(pair_list)} unique vessel pairs with proximity events")
    return pair_list


def get_proximity_times(prox_df: pd.DataFrame, v1: int, v2: int) -> np.ndarray:
    """Get timestamps of proximity events for a vessel pair."""
    mask = (prox_df['vessel_id1'] == v1) & (prox_df['vessel_id2'] == v2)
    return prox_df.loc[mask, 't'].values


def interpolate_trajectory(times, lons, lats, speeds, headings, courses, target_times):
    """
    Linearly interpolate a vessel trajectory to target time points.
    Angles are interpolated via sin/cos decomposition to handle wraparound.
    """
    lons_i = np.interp(target_times, times, lons)
    lats_i = np.interp(target_times, times, lats)
    speeds_i = np.interp(target_times, times, speeds)
    
    # Interpolate angles via sin/cos to handle 359° → 1° wraparound
    sin_h = np.interp(target_times, times, np.sin(np.radians(headings)))
    cos_h = np.interp(target_times, times, np.cos(np.radians(headings)))
    sin_c = np.interp(target_times, times, np.sin(np.radians(courses)))
    cos_c = np.interp(target_times, times, np.cos(np.radians(courses)))
    
    return lons_i, lats_i, speeds_i, sin_c, cos_c, sin_h, cos_h


def align_pair_trajectories(
    pos_df: pd.DataFrame,
    v1_id: int,
    v2_id: int,
    resample_interval_s: int = RESAMPLE_INTERVAL_S
) -> Optional[Dict]:
    """
    Align two vessels' trajectories to a common regular time grid.
    
    Returns None if insufficient overlap, otherwise dict with aligned data.
    """
    v1_df = pos_df[pos_df['vessel_id'] == v1_id].sort_values('t')
    v2_df = pos_df[pos_df['vessel_id'] == v2_id].sort_values('t')
    
    min_points = SEQ_LEN + HORIZON + 5  # need enough for sliding windows
    if len(v1_df) < min_points or len(v2_df) < min_points:
        return None
    
    # Overlapping time range
    t_start = max(v1_df['t'].min(), v2_df['t'].min())
    t_end = min(v1_df['t'].max(), v2_df['t'].max())
    
    interval_ms = resample_interval_s * 1000
    if t_end - t_start < min_points * interval_ms:
        return None
    
    # Regular time grid
    target_times = np.arange(t_start, t_end, interval_ms)
    if len(target_times) < min_points:
        return None
    
    result = {}
    for name, df in [('v1', v1_df), ('v2', v2_df)]:
        t = df['t'].values
        lon_i, lat_i, speed_i, sin_c, cos_c, sin_h, cos_h = interpolate_trajectory(
            t, df['lon'].values, df['lat'].values,
            df['speed'].values, df['heading'].values, df['course'].values,
            target_times
        )
        result[name] = {
            'lon': lon_i,
            'lat': lat_i,
            'speed': speed_i,
            'sin_course': sin_c,
            'cos_course': cos_c,
            'sin_heading': sin_h,
            'cos_heading': cos_h,
        }
    
    result['times'] = target_times
    return result


# ═══════════════════════════════════════════════════════════════════════
# Normalization
# ═══════════════════════════════════════════════════════════════════════

def normalize_vessel_data(vessel_data: Dict, norm_stats: Dict) -> Dict:
    """Z-score normalize lon, lat, speed (sin/cos are already bounded)."""
    out = dict(vessel_data)  # shallow copy
    for col in ['lon', 'lat', 'speed']:
        mean, std = norm_stats[col]
        out[col] = (vessel_data[col] - mean) / std
    return out


def denormalize_lonlat(lon_n, lat_n, norm_stats):
    """Reverse z-score for lon/lat to get degrees."""
    lon = lon_n * norm_stats['lon'][1] + norm_stats['lon'][0]
    lat = lat_n * norm_stats['lat'][1] + norm_stats['lat'][0]
    return lon, lat


# ═══════════════════════════════════════════════════════════════════════
# LSTM prediction (virtual node generation)
# ═══════════════════════════════════════════════════════════════════════

def make_lstm_input_sequence(vessel_norm: Dict, start_idx: int, seq_len: int = SEQ_LEN) -> np.ndarray:
    """
    Build a (seq_len, 7) input array for the LSTM from normalized vessel data.
    Feature order matches LSTM training: [lon, lat, speed, sin_c, cos_c, sin_h, cos_h]
    """
    seq = np.zeros((seq_len, 7))
    for j in range(seq_len):
        idx = start_idx + j
        seq[j, 0] = vessel_norm['lon'][idx]
        seq[j, 1] = vessel_norm['lat'][idx]
        seq[j, 2] = vessel_norm['speed'][idx]
        seq[j, 3] = vessel_norm['sin_course'][idx]
        seq[j, 4] = vessel_norm['cos_course'][idx]
        seq[j, 5] = vessel_norm['sin_heading'][idx]
        seq[j, 6] = vessel_norm['cos_heading'][idx]
    return seq


def predict_future_positions(model, observed_seq: np.ndarray, device: str = 'cpu') -> np.ndarray:
    """
    Use LSTM Seq2Seq to predict H future positions.
    
    Args:
        model: Pretrained LSTMSeq2Seq
        observed_seq: (seq_len, 7) normalized features
        device: torch device
    
    Returns:
        (H, 5) predicted [lon, lat, speed, sin_course, cos_course] (normalized)
    """
    with torch.no_grad():
        x = torch.tensor(observed_seq, dtype=torch.float32).unsqueeze(0).to(device)
        pred = model.predict(x)  # (1, H, 5)
        return pred.squeeze(0).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════
# Graph construction
# ═══════════════════════════════════════════════════════════════════════

def build_single_graph(
    v1_obs_norm: np.ndarray,
    v2_obs_norm: np.ndarray,
    v1_pred_norm: np.ndarray,
    v2_pred_norm: np.ndarray,
    v1_obs_raw_lonlat: np.ndarray,
    v2_obs_raw_lonlat: np.ndarray,
    v1_gt_raw_lonlat: np.ndarray,
    v2_gt_raw_lonlat: np.ndarray,
    norm_stats: Dict,
) -> Optional[Dict]:
    """
    Build a single graph sample for collision prediction.
    
    Args:
        v1_obs_norm: (k, 7) Vessel 1 observed features (normalized)
        v2_obs_norm: (k, 7) Vessel 2 observed features (normalized)
        v1_pred_norm: (H, 5) Vessel 1 LSTM predictions (normalized)
        v2_pred_norm: (H, 5) Vessel 2 LSTM predictions (normalized)
        v1_obs_raw_lonlat: (k, 2) Vessel 1 observed [lon, lat] in degrees
        v2_obs_raw_lonlat: (k, 2) Vessel 2 observed [lon, lat] in degrees
        v1_gt_raw_lonlat: (H, 2) Vessel 1 ground-truth future [lon, lat] degrees
        v2_gt_raw_lonlat: (H, 2) Vessel 2 ground-truth future [lon, lat] degrees
        norm_stats: Normalization statistics
    
    Returns:
        Dict with node_features, adjacency, A_hat, node_labels, graph_label, metadata
    """
    k = len(v1_obs_norm)
    H = len(v1_pred_norm)
    N = k + H  # nodes per vessel
    total_nodes = 2 * N
    
    # ── Collect all normalized positions for both vessels ──────────
    # Observed: use normalized features directly
    # Predicted: use LSTM predictions (what the model would see at inference)
    v1_all_lon_n = np.concatenate([v1_obs_norm[:, 0], v1_pred_norm[:, 0]])
    v1_all_lat_n = np.concatenate([v1_obs_norm[:, 1], v1_pred_norm[:, 1]])
    v1_all_speed_n = np.concatenate([v1_obs_norm[:, 2], v1_pred_norm[:, 2]])
    v1_all_sinc = np.concatenate([v1_obs_norm[:, 3], v1_pred_norm[:, 3]])
    v1_all_cosc = np.concatenate([v1_obs_norm[:, 4], v1_pred_norm[:, 4]])
    
    v2_all_lon_n = np.concatenate([v2_obs_norm[:, 0], v2_pred_norm[:, 0]])
    v2_all_lat_n = np.concatenate([v2_obs_norm[:, 1], v2_pred_norm[:, 1]])
    v2_all_speed_n = np.concatenate([v2_obs_norm[:, 2], v2_pred_norm[:, 2]])
    v2_all_sinc = np.concatenate([v2_obs_norm[:, 3], v2_pred_norm[:, 3]])
    v2_all_cosc = np.concatenate([v2_obs_norm[:, 4], v2_pred_norm[:, 4]])
    
    # ── Compute inter-vessel features (from available predictions) ──
    rel_lon = v1_all_lon_n - v2_all_lon_n   # relative longitude (normalized)
    rel_lat = v1_all_lat_n - v2_all_lat_n   # relative latitude (normalized)
    # Euclidean distance in normalized space (proxy for real distance)
    dist_norm = np.sqrt(rel_lon**2 + rel_lat**2)
    # Normalize distance to [0,1] range (max ~4 in normalized coords)
    dist_norm_scaled = dist_norm / max(dist_norm.max(), 1e-6)
    
    # ── Node features ────────────────────────────────────────────────
    # [lon_n, lat_n, speed_n, sin_c, cos_c, is_virtual, vessel_id, time_norm,
    #  dist_to_other_norm, rel_lon_to_other, rel_lat_to_other]
    node_features = np.zeros((total_nodes, NODE_FEAT_DIM), dtype=np.float32)
    
    for i in range(N):
        is_virtual = 0.0 if i < k else 1.0
        t_norm = i / max(N - 1, 1)
        
        # Vessel 1
        node_features[i] = [
            v1_all_lon_n[i], v1_all_lat_n[i], v1_all_speed_n[i],
            v1_all_sinc[i], v1_all_cosc[i],
            is_virtual, 0.0, t_norm,
            dist_norm_scaled[i], rel_lon[i], rel_lat[i]
        ]
        # Vessel 2 (relative features are negated)
        node_features[N + i] = [
            v2_all_lon_n[i], v2_all_lat_n[i], v2_all_speed_n[i],
            v2_all_sinc[i], v2_all_cosc[i],
            is_virtual, 1.0, t_norm,
            dist_norm_scaled[i], -rel_lon[i], -rel_lat[i]
        ]
    
    # ── Adjacency ────────────────────────────────────────────────────
    A = build_adjacency_matrix(N, num_vessels=2)
    A_hat = compute_normalized_adjacency(A)
    
    # ── Node labels based on GROUND-TRUTH distances ──────────────────
    # Denormalize predicted positions for distance computation
    v1_pred_lon, v1_pred_lat = denormalize_lonlat(
        v1_pred_norm[:, 0], v1_pred_norm[:, 1], norm_stats
    )
    v2_pred_lon, v2_pred_lat = denormalize_lonlat(
        v2_pred_norm[:, 0], v2_pred_norm[:, 1], norm_stats
    )
    
    # Concatenate observed (raw degrees) + ground-truth future (raw degrees)
    v1_all_lon = np.concatenate([v1_obs_raw_lonlat[:, 0], v1_gt_raw_lonlat[:, 0]])
    v1_all_lat = np.concatenate([v1_obs_raw_lonlat[:, 1], v1_gt_raw_lonlat[:, 1]])
    v2_all_lon = np.concatenate([v2_obs_raw_lonlat[:, 0], v2_gt_raw_lonlat[:, 0]])
    v2_all_lat = np.concatenate([v2_obs_raw_lonlat[:, 1], v2_gt_raw_lonlat[:, 1]])
    
    distances = np.zeros(N)
    node_labels = np.zeros(total_nodes, dtype=np.int64)
    
    for i in range(N):
        dist = haversine_distance(
            v1_all_lon[i], v1_all_lat[i],
            v2_all_lon[i], v2_all_lat[i]
        )
        distances[i] = dist
        
        if dist < COLLISION_DIST_M:
            label = 2  # collision
        elif dist < WARNING_DIST_M:
            label = 1  # warning
        else:
            label = 0  # safe
        
        # Both vessels' nodes at same time step get same label
        node_labels[i] = label
        node_labels[N + i] = label
    
    # ── Graph-level label ────────────────────────────────────────────
    # Collision if any PREDICTED node pair is within warning distance
    # Using WARNING threshold for graph label (more balanced positive class)
    future_distances = distances[k:]  # only look at predicted time steps
    graph_label = 1 if np.any(future_distances < WARNING_DIST_M) else 0
    
    # Strict collision label (for reference)
    graph_label_strict = 1 if np.any(future_distances < COLLISION_DIST_M) else 0
    
    return {
        'node_features': torch.tensor(node_features, dtype=torch.float32),
        'adjacency': A,
        'A_hat': A_hat,
        'node_labels': torch.tensor(node_labels, dtype=torch.long),
        'graph_label': torch.tensor(graph_label, dtype=torch.float32),
        'graph_label_strict': torch.tensor(graph_label_strict, dtype=torch.float32),
        'distances': distances,
        'future_distances': future_distances,
        'k_obs': k,
        'H_pred': H,
    }


# ═══════════════════════════════════════════════════════════════════════
# Dataset builder
# ═══════════════════════════════════════════════════════════════════════

def build_dataset(
    pos_df: pd.DataFrame,
    prox_df: pd.DataFrame,
    lstm_model: torch.nn.Module,
    norm_stats: Dict,
    device: str = 'cpu',
    max_windows_per_pair: int = 50,
    stride: int = 3,
) -> List[Dict]:
    """
    Build collision graph dataset from all vessel pairs.
    
    For each pair:
    1. Align trajectories in time
    2. Slide a window across the aligned trajectories
    3. Use LSTM to predict future positions (virtual nodes)
    4. Build graph and label based on ground-truth proximity
    
    Args:
        pos_df: Raw vessel positions DataFrame
        prox_df: Proximity events DataFrame
        lstm_model: Pretrained LSTM Seq2Seq
        norm_stats: Normalization statistics
        device: torch device
        max_windows_per_pair: Max graph samples per vessel pair
        stride: Sliding window stride
    
    Returns:
        List of graph dicts
    """
    pairs = identify_vessel_pairs(prox_df)
    all_graphs = []
    pair_stats = {'pairs_processed': 0, 'pairs_skipped': 0,
                  'positive_graphs': 0, 'negative_graphs': 0}
    
    for v1_id, v2_id in tqdm(pairs, desc="Building graphs"):
        # Align trajectories
        aligned = align_pair_trajectories(pos_df, v1_id, v2_id)
        if aligned is None:
            pair_stats['pairs_skipped'] += 1
            continue
        
        pair_stats['pairs_processed'] += 1
        
        # Normalize
        v1_norm = normalize_vessel_data(aligned['v1'], norm_stats)
        v2_norm = normalize_vessel_data(aligned['v2'], norm_stats)
        
        n_points = len(aligned['times'])
        n_windows = min(
            (n_points - SEQ_LEN - HORIZON) // stride,
            max_windows_per_pair
        )
        
        if n_windows <= 0:
            pair_stats['pairs_skipped'] += 1
            continue
        
        for w in range(n_windows):
            start = w * stride
            if start + SEQ_LEN + HORIZON > n_points:
                break
            
            # ── Observed sequences (for LSTM input) ──────────────
            v1_seq = make_lstm_input_sequence(v1_norm, start, SEQ_LEN)
            v2_seq = make_lstm_input_sequence(v2_norm, start, SEQ_LEN)
            
            # ── LSTM predictions (virtual nodes) ─────────────────
            v1_pred = predict_future_positions(lstm_model, v1_seq, device)
            v2_pred = predict_future_positions(lstm_model, v2_seq, device)
            
            # ── Raw (degree) positions for distance labels ───────
            obs_end = start + SEQ_LEN
            fut_end = obs_end + HORIZON
            
            v1_obs_raw = np.column_stack([
                aligned['v1']['lon'][start:obs_end],
                aligned['v1']['lat'][start:obs_end]
            ])
            v2_obs_raw = np.column_stack([
                aligned['v2']['lon'][start:obs_end],
                aligned['v2']['lat'][start:obs_end]
            ])
            v1_gt_raw = np.column_stack([
                aligned['v1']['lon'][obs_end:fut_end],
                aligned['v1']['lat'][obs_end:fut_end]
            ])
            v2_gt_raw = np.column_stack([
                aligned['v2']['lon'][obs_end:fut_end],
                aligned['v2']['lat'][obs_end:fut_end]
            ])
            
            # ── Build graph ──────────────────────────────────────
            graph = build_single_graph(
                v1_obs_norm=v1_seq,
                v2_obs_norm=v2_seq,
                v1_pred_norm=v1_pred,
                v2_pred_norm=v2_pred,
                v1_obs_raw_lonlat=v1_obs_raw,
                v2_obs_raw_lonlat=v2_obs_raw,
                v1_gt_raw_lonlat=v1_gt_raw,
                v2_gt_raw_lonlat=v2_gt_raw,
                norm_stats=norm_stats,
            )
            
            if graph is not None:
                graph['pair'] = (v1_id, v2_id)
                all_graphs.append(graph)
                
                if graph['graph_label'].item() == 1:
                    pair_stats['positive_graphs'] += 1
                else:
                    pair_stats['negative_graphs'] += 1
    
    print(f"\n{'='*60}")
    print(f"Dataset construction complete:")
    print(f"  Pairs processed:  {pair_stats['pairs_processed']}")
    print(f"  Pairs skipped:    {pair_stats['pairs_skipped']}")
    print(f"  Total graphs:     {len(all_graphs)}")
    print(f"  Positive (coll):  {pair_stats['positive_graphs']}")
    print(f"  Negative (safe):  {pair_stats['negative_graphs']}")
    if len(all_graphs) > 0:
        pos_rate = pair_stats['positive_graphs'] / len(all_graphs) * 100
        print(f"  Positive rate:    {pos_rate:.1f}%")
    print(f"{'='*60}")
    
    return all_graphs


def split_dataset(
    graphs: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split graph dataset by vessel pairs to avoid data leakage.
    All graphs from a pair go into the same split.
    """
    # Group by pair
    pair_groups = defaultdict(list)
    for g in graphs:
        pair_groups[g['pair']].append(g)
    
    # Shuffle pairs
    rng = np.random.RandomState(seed)
    pair_keys = list(pair_groups.keys())
    rng.shuffle(pair_keys)
    
    n = len(pair_keys)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_pairs = pair_keys[:n_train]
    val_pairs = pair_keys[n_train:n_train + n_val]
    test_pairs = pair_keys[n_train + n_val:]
    
    train_graphs = [g for p in train_pairs for g in pair_groups[p]]
    val_graphs = [g for p in val_pairs for g in pair_groups[p]]
    test_graphs = [g for p in test_pairs for g in pair_groups[p]]
    
    # Shuffle within splits
    rng.shuffle(train_graphs)
    rng.shuffle(val_graphs)
    rng.shuffle(test_graphs)
    
    print(f"\nDataset split (by vessel pair):")
    print(f"  Train: {len(train_graphs)} graphs from {len(train_pairs)} pairs")
    print(f"  Val:   {len(val_graphs)} graphs from {len(val_pairs)} pairs")
    print(f"  Test:  {len(test_graphs)} graphs from {len(test_pairs)} pairs")
    
    return train_graphs, val_graphs, test_graphs


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build collision graph dataset")
    parser.add_argument('--lstm-checkpoint', type=str,
                        default='checkpoints/seq2seq_h6_best.pt',
                        help='Path to pretrained LSTM Seq2Seq checkpoint')
    parser.add_argument('--output-dir', type=str,
                        default='data/processed/collision_graphs',
                        help='Output directory for graph dataset')
    parser.add_argument('--max-windows', type=int, default=50,
                        help='Max graph samples per vessel pair')
    parser.add_argument('--stride', type=int, default=3,
                        help='Sliding window stride')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load data
    pos_df, prox_df = load_raw_data()
    norm_stats = load_norm_stats()
    lstm_model = load_pretrained_lstm(args.lstm_checkpoint, device)
    
    # Build dataset
    graphs = build_dataset(
        pos_df, prox_df, lstm_model, norm_stats, device,
        max_windows_per_pair=args.max_windows,
        stride=args.stride
    )
    
    if len(graphs) == 0:
        print("ERROR: No graphs were created. Check data.")
        return
    
    # Split
    train_graphs, val_graphs, test_graphs = split_dataset(graphs, seed=args.seed)
    
    # Save
    for name, data in [('train', train_graphs), ('val', val_graphs), ('test', test_graphs)]:
        path = os.path.join(args.output_dir, f'{name}_graphs.pt')
        torch.save(data, path)
        print(f"Saved {name}: {len(data)} graphs → {path}")
    
    # Save metadata
    meta = {
        'collision_dist_m': COLLISION_DIST_M,
        'warning_dist_m': WARNING_DIST_M,
        'seq_len': SEQ_LEN,
        'horizon': HORIZON,
        'node_feat_dim': NODE_FEAT_DIM,
        'resample_interval_s': RESAMPLE_INTERVAL_S,
        'total_graphs': len(graphs),
        'train_graphs': len(train_graphs),
        'val_graphs': len(val_graphs),
        'test_graphs': len(test_graphs),
        'norm_stats': norm_stats,
        'stride': args.stride,
        'max_windows_per_pair': args.max_windows,
    }
    meta_path = os.path.join(args.output_dir, 'metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata → {meta_path}")


if __name__ == '__main__':
    main()
