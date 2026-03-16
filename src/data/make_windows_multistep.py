"""
Create sliding window datasets for multi-step trajectory prediction.
Run with: python -m src.data.make_windows_multistep --seq-len 10 --horizon 6

This script extends make_windows.py to support multi-step (horizon H) prediction.
For each input sequence of seq_len timesteps, we predict the next H timesteps.
"""

import os
import argparse
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
import json


def load_and_clean_data(data_path: str) -> pd.DataFrame:
    """Load raw data and perform cleaning operations."""
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    initial_rows = len(df)
    print(f"Initial rows: {initial_rows:,}")
    
    df = df.sort_values(['vessel_id', 't']).reset_index(drop=True)
    df = df.drop_duplicates(subset=['vessel_id', 't'], keep='first')
    print(f"After removing duplicates: {len(df):,} rows")
    
    required_cols = ['vessel_id', 't', 'lon', 'lat', 'heading', 'course', 'speed']
    df = df.dropna(subset=required_cols)
    print(f"After dropping missing values: {len(df):,} rows")
    
    print(f"Removed {initial_rows - len(df):,} rows during cleaning")
    return df


def add_sincos_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add sin/cos encoded angle features."""
    df['sin_course'] = np.sin(np.radians(df['course']))
    df['cos_course'] = np.cos(np.radians(df['course']))
    df['sin_heading'] = np.sin(np.radians(df['heading']))
    df['cos_heading'] = np.cos(np.radians(df['heading']))
    return df


def split_vessels(
    vessel_ids: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split vessel IDs into train/val/test sets."""
    np.random.seed(seed)
    vessel_ids = np.array(vessel_ids)
    np.random.shuffle(vessel_ids)
    
    n = len(vessel_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_ids = vessel_ids[:n_train]
    val_ids = vessel_ids[n_train:n_train + n_val]
    test_ids = vessel_ids[n_train + n_val:]
    
    return train_ids, val_ids, test_ids


def create_windows_multistep_for_vessel(
    vessel_df: pd.DataFrame,
    seq_len: int,
    horizon: int,
    feature_cols: List[str],
    target_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sliding windows for multi-step prediction for a single vessel.
    
    Args:
        vessel_df: DataFrame for one vessel, sorted by time
        seq_len: Number of timesteps in input sequence
        horizon: Number of future timesteps to predict (H)
        feature_cols: Columns to use as features
        target_cols: Columns to predict
    
    Returns:
        Tuple of (X, y, timestamps) where:
        - X: (n_windows, seq_len, n_features)
        - y: (n_windows, horizon, n_targets)
        - timestamps: (n_windows, horizon) timestamps of targets
    """
    # Need at least seq_len + horizon observations
    if len(vessel_df) < seq_len + horizon:
        return np.array([]), np.array([]), np.array([])
    
    features = vessel_df[feature_cols].values
    targets = vessel_df[target_cols].values
    timestamps = vessel_df['t'].values
    
    n_windows = len(vessel_df) - seq_len - horizon + 1
    
    X = np.zeros((n_windows, seq_len, len(feature_cols)))
    y = np.zeros((n_windows, horizon, len(target_cols)))
    t_targets = np.zeros((n_windows, horizon))
    
    for i in range(n_windows):
        X[i] = features[i:i + seq_len]
        # Targets are the next H steps after input sequence
        y[i] = targets[i + seq_len:i + seq_len + horizon]
        t_targets[i] = timestamps[i + seq_len:i + seq_len + horizon]
    
    return X, y, t_targets


def compute_normalization_stats(
    df: pd.DataFrame,
    train_vessel_ids: np.ndarray
) -> Dict[str, Tuple[float, float]]:
    """Compute normalization statistics from training data only."""
    train_df = df[df['vessel_id'].isin(train_vessel_ids)]
    
    stats = {}
    for col in ['lon', 'lat', 'speed']:
        mean = train_df[col].mean()
        std = train_df[col].std()
        if std < 1e-8:
            std = 1.0
        stats[col] = (float(mean), float(std))
    
    return stats


def normalize_features(
    df: pd.DataFrame,
    stats: Dict[str, Tuple[float, float]]
) -> pd.DataFrame:
    """Apply z-score normalization to continuous features."""
    df = df.copy()
    for col, (mean, std) in stats.items():
        df[col] = (df[col] - mean) / std
    return df


def main():
    parser = argparse.ArgumentParser(description="Create multi-step sliding window datasets")
    parser.add_argument('--seq-len', type=int, default=10, help='Input sequence length')
    parser.add_argument('--horizon', type=int, default=6, help='Prediction horizon (H future steps)')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Train split ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    # Paths
    raw_path = os.path.join("data", "raw", "vessel_positions.csv")
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    
    # Load and clean data
    df = load_and_clean_data(raw_path)
    df = add_sincos_features(df)
    
    # Define feature and target columns
    feature_cols = ['lon', 'lat', 'speed', 'sin_course', 'cos_course', 'sin_heading', 'cos_heading']
    target_cols = ['lon', 'lat', 'speed', 'sin_course', 'cos_course']
    
    # Split vessels
    vessel_ids = df['vessel_id'].unique()
    print(f"\nTotal vessels: {len(vessel_ids)}")
    
    train_ids, val_ids, test_ids = split_vessels(
        vessel_ids, args.train_ratio, args.val_ratio, args.seed
    )
    print(f"Train vessels: {len(train_ids)}")
    print(f"Val vessels: {len(val_ids)}")
    print(f"Test vessels: {len(test_ids)}")
    
    # Compute normalization stats from training data
    norm_stats = compute_normalization_stats(df, train_ids)
    print(f"\nNormalization statistics (from train set):")
    for col, (mean, std) in norm_stats.items():
        print(f"  {col}: mean={mean:.4f}, std={std:.4f}")
    
    # Normalize data
    df_norm = normalize_features(df, norm_stats)
    
    # Create windows for each split
    splits = {
        'train': train_ids,
        'val': val_ids,
        'test': test_ids
    }
    
    for split_name, split_ids in splits.items():
        print(f"\nProcessing {split_name} split (horizon={args.horizon})...")
        
        X_list = []
        y_list = []
        t_list = []
        vessel_id_list = []
        
        for vid in split_ids:
            vessel_df = df_norm[df_norm['vessel_id'] == vid].copy()
            X, y, t = create_windows_multistep_for_vessel(
                vessel_df, args.seq_len, args.horizon, feature_cols, target_cols
            )
            if len(X) > 0:
                X_list.append(X)
                y_list.append(y)
                t_list.append(t)
                vessel_id_list.extend([vid] * len(X))
        
        if len(X_list) == 0:
            print(f"  Warning: No windows created for {split_name}")
            continue
        
        X_split = np.concatenate(X_list, axis=0)
        y_split = np.concatenate(y_list, axis=0)
        t_split = np.concatenate(t_list, axis=0)
        vessel_ids_split = np.array(vessel_id_list)
        
        print(f"  {split_name}: X={X_split.shape}, y={y_split.shape}")
        
        # Save arrays with multistep suffix
        suffix = f"_multistep_h{args.horizon}"
        np.save(os.path.join(processed_dir, f'X_{split_name}{suffix}.npy'), X_split)
        np.save(os.path.join(processed_dir, f'y_{split_name}{suffix}.npy'), y_split)
        np.save(os.path.join(processed_dir, f't_{split_name}{suffix}.npy'), t_split)
        np.save(os.path.join(processed_dir, f'vessel_ids_{split_name}{suffix}.npy'), vessel_ids_split)
    
    # Save metadata
    metadata = {
        'seq_len': args.seq_len,
        'horizon': args.horizon,
        'feature_cols': feature_cols,
        'target_cols': target_cols,
        'norm_stats': norm_stats,
        'train_vessel_ids': train_ids.tolist(),
        'val_vessel_ids': val_ids.tolist(),
        'test_vessel_ids': test_ids.tolist(),
        'seed': args.seed
    }
    
    metadata_path = os.path.join(processed_dir, f'metadata_multistep_h{args.horizon}.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSaved multi-step processed data to {processed_dir}/")
    print(f"Horizon: {args.horizon} steps")
    print("Files created:")
    print(f"  - X_{{train,val,test}}_multistep_h{args.horizon}.npy")
    print(f"  - y_{{train,val,test}}_multistep_h{args.horizon}.npy")
    print(f"  - t_{{train,val,test}}_multistep_h{args.horizon}.npy")
    print(f"  - vessel_ids_{{train,val,test}}_multistep_h{args.horizon}.npy")
    print(f"  - metadata_multistep_h{args.horizon}.json")


if __name__ == "__main__":
    main()
