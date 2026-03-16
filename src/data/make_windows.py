"""
Create sliding window datasets for trajectory prediction.
Run with: python -m src.data.make_windows --seq-len 10

This script:
1. Loads raw vessel positions
2. Cleans and preprocesses data
3. Creates sliding window sequences per vessel
4. Splits by vessel_id into train/val/test
5. Saves processed numpy arrays to data/processed/
"""

import os
import argparse
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
import json


def load_and_clean_data(data_path: str) -> pd.DataFrame:
    """
    Load raw data and perform cleaning operations.
    
    Args:
        data_path: Path to vessel_positions.csv
    
    Returns:
        Cleaned DataFrame
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    initial_rows = len(df)
    print(f"Initial rows: {initial_rows:,}")
    
    # Sort by vessel_id and timestamp
    df = df.sort_values(['vessel_id', 't']).reset_index(drop=True)
    
    # Remove duplicates (same vessel_id, t)
    df = df.drop_duplicates(subset=['vessel_id', 't'], keep='first')
    print(f"After removing duplicates: {len(df):,} rows")
    
    # Drop rows with missing values in key columns
    required_cols = ['vessel_id', 't', 'lon', 'lat', 'heading', 'course', 'speed']
    df = df.dropna(subset=required_cols)
    print(f"After dropping missing values: {len(df):,} rows")
    
    print(f"Removed {initial_rows - len(df):,} rows during cleaning")
    
    return df


def add_sincos_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add sin/cos encoded angle features.
    
    Args:
        df: DataFrame with heading and course columns
    
    Returns:
        DataFrame with additional sin/cos columns
    """
    # Convert degrees to radians and compute sin/cos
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
    """
    Split vessel IDs into train/val/test sets.
    
    Args:
        vessel_ids: Array of unique vessel IDs
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        seed: Random seed
    
    Returns:
        Tuple of (train_ids, val_ids, test_ids)
    """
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


def create_windows_for_vessel(
    vessel_df: pd.DataFrame,
    seq_len: int,
    feature_cols: List[str],
    target_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sliding windows for a single vessel.
    
    Args:
        vessel_df: DataFrame for one vessel, sorted by time
        seq_len: Number of timesteps in input sequence
        feature_cols: Columns to use as features
        target_cols: Columns to predict
    
    Returns:
        Tuple of (X, y, timestamps) where:
        - X: (n_windows, seq_len, n_features)
        - y: (n_windows, n_targets)
        - timestamps: (n_windows,) timestamps of target
    """
    if len(vessel_df) < seq_len + 1:
        return np.array([]), np.array([]), np.array([])
    
    features = vessel_df[feature_cols].values
    targets = vessel_df[target_cols].values
    timestamps = vessel_df['t'].values
    
    n_windows = len(vessel_df) - seq_len
    
    X = np.zeros((n_windows, seq_len, len(feature_cols)))
    y = np.zeros((n_windows, len(target_cols)))
    t_targets = np.zeros(n_windows)
    
    for i in range(n_windows):
        X[i] = features[i:i + seq_len]
        y[i] = targets[i + seq_len]  # Target is next step
        t_targets[i] = timestamps[i + seq_len]
    
    return X, y, t_targets


def compute_normalization_stats(
    df: pd.DataFrame,
    train_vessel_ids: np.ndarray
) -> Dict[str, Tuple[float, float]]:
    """
    Compute normalization statistics from training data only.
    
    Args:
        df: Full DataFrame
        train_vessel_ids: IDs of training vessels
    
    Returns:
        Dictionary mapping column names to (mean, std)
    """
    train_df = df[df['vessel_id'].isin(train_vessel_ids)]
    
    stats = {}
    for col in ['lon', 'lat', 'speed']:
        mean = train_df[col].mean()
        std = train_df[col].std()
        # Avoid division by zero
        if std < 1e-8:
            std = 1.0
        stats[col] = (float(mean), float(std))
    
    return stats


def normalize_features(
    df: pd.DataFrame,
    stats: Dict[str, Tuple[float, float]]
) -> pd.DataFrame:
    """
    Apply z-score normalization to continuous features.
    
    Args:
        df: DataFrame to normalize
        stats: Dictionary with (mean, std) for each column
    
    Returns:
        Normalized DataFrame
    """
    df = df.copy()
    for col, (mean, std) in stats.items():
        df[col] = (df[col] - mean) / std
    return df


def main():
    parser = argparse.ArgumentParser(description="Create sliding window datasets")
    parser.add_argument('--seq-len', type=int, default=10, help='Sequence length')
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
    
    # Add sin/cos features
    df = add_sincos_features(df)
    
    # Define feature and target columns
    # Features: lon, lat, speed, sin_course, cos_course, sin_heading, cos_heading
    feature_cols = ['lon', 'lat', 'speed', 'sin_course', 'cos_course', 'sin_heading', 'cos_heading']
    # Targets: lon, lat, speed, sin_course, cos_course (predict next step)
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
        print(f"\nProcessing {split_name} split...")
        
        X_list = []
        y_list = []
        t_list = []
        vessel_id_list = []
        
        for vid in split_ids:
            vessel_df = df_norm[df_norm['vessel_id'] == vid].copy()
            X, y, t = create_windows_for_vessel(
                vessel_df, args.seq_len, feature_cols, target_cols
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
        
        # Save arrays
        np.save(os.path.join(processed_dir, f'X_{split_name}.npy'), X_split)
        np.save(os.path.join(processed_dir, f'y_{split_name}.npy'), y_split)
        np.save(os.path.join(processed_dir, f't_{split_name}.npy'), t_split)
        np.save(os.path.join(processed_dir, f'vessel_ids_{split_name}.npy'), vessel_ids_split)
    
    # Save metadata
    metadata = {
        'seq_len': args.seq_len,
        'feature_cols': feature_cols,
        'target_cols': target_cols,
        'norm_stats': norm_stats,
        'train_vessel_ids': train_ids.tolist(),
        'val_vessel_ids': val_ids.tolist(),
        'test_vessel_ids': test_ids.tolist(),
        'seed': args.seed
    }
    
    with open(os.path.join(processed_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSaved processed data to {processed_dir}/")
    print("Files created:")
    print("  - X_train.npy, y_train.npy, t_train.npy, vessel_ids_train.npy")
    print("  - X_val.npy, y_val.npy, t_val.npy, vessel_ids_val.npy")
    print("  - X_test.npy, y_test.npy, t_test.npy, vessel_ids_test.npy")
    print("  - metadata.json")


if __name__ == "__main__":
    main()
