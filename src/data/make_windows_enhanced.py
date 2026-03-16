"""
Enhanced feature engineering for maritime trajectory prediction.

Adds derived features beyond raw observations:
- Acceleration (speed change rate)
- Turn rate (course change rate)  
- Motion variance (speed/course variability)
- Time since last maneuver
- Distance traveled

Run with: python -m src.data.make_windows_enhanced --seq-len 10 --horizon 6
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils_geo import haversine_distance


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


def add_enhanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add enhanced features for better trajectory prediction.
    
    New features:
    1. acceleration - speed change rate
    2. turn_rate - course change rate
    3. speed_variance - speed variability over recent history
    4. course_variance - course variability over recent history
    5. time_since_maneuver - timesteps since last significant change
    6. distance_traveled - cumulative distance in recent window
    """
    print("\nEngineering enhanced features...")
    
    # Sort by vessel and time
    df = df.sort_values(['vessel_id', 't']).reset_index(drop=True)
    
    # 1. Sin/cos encoding for angles (existing)
    df['sin_course'] = np.sin(np.radians(df['course']))
    df['cos_course'] = np.cos(np.radians(df['course']))
    df['sin_heading'] = np.sin(np.radians(df['heading']))
    df['cos_heading'] = np.cos(np.radians(df['heading']))
    
    # 2. Time delta (seconds between observations)
    df['time_delta'] = df.groupby('vessel_id')['t'].diff() / 1000.0  # Convert ms to s
    df['time_delta'] = df['time_delta'].fillna(0)
    
    # 3. Acceleration (speed change per second)
    df['speed_change'] = df.groupby('vessel_id')['speed'].diff()
    df['acceleration'] = df['speed_change'] / df['time_delta'].replace(0, 1)  # Avoid div by 0
    df['acceleration'] = df['acceleration'].fillna(0)
    
    # 4. Turn rate (course change per second in degrees)
    df['course_change'] = df.groupby('vessel_id')['course'].diff()
    # Handle circular wrapping (e.g., 359 -> 1 = +2, not +358)
    df['course_change'] = df['course_change'].apply(
        lambda x: x - 360 if x > 180 else (x + 360 if x < -180 else x)
    )
    df['turn_rate'] = df['course_change'] / df['time_delta'].replace(0, 1)
    df['turn_rate'] = df['turn_rate'].fillna(0)
    
    # 5. Distance traveled (haversine distance to previous point)
    def compute_distance_for_group(group):
        distances = [0.0]  # First point has no previous
        for i in range(1, len(group)):
            dist = haversine_distance(
                group.iloc[i-1]['lon'], group.iloc[i-1]['lat'],
                group.iloc[i]['lon'], group.iloc[i]['lat']
            )
            distances.append(dist)
        return pd.Series(distances, index=group.index)
    
    df['distance_step'] = df.groupby('vessel_id').apply(
        compute_distance_for_group
    ).reset_index(level=0, drop=True)
    
    # 6. Rolling statistics (window size 5)
    window = 5
    df['speed_variance'] = df.groupby('vessel_id')['speed'].transform(
        lambda x: x.rolling(window, min_periods=1).std()
    ).fillna(0)
    
    # Course variance (using sin/cos to handle circularity)
    df['course_sin_var'] = df.groupby('vessel_id')['sin_course'].transform(
        lambda x: x.rolling(window, min_periods=1).std()
    ).fillna(0)
    df['course_cos_var'] = df.groupby('vessel_id')['cos_course'].transform(
        lambda x: x.rolling(window, min_periods=1).std()
    ).fillna(0)
    df['course_variance'] = np.sqrt(df['course_sin_var']**2 + df['course_cos_var']**2)
    
    # 7. Time since last maneuver
    # Define maneuver as: |acceleration| > 0.5 knots/s OR |turn_rate| > 5 deg/s
    df['is_maneuvering'] = (
        (df['acceleration'].abs() > 0.5) | 
        (df['turn_rate'].abs() > 5)
    )
    
    # Count timesteps since last maneuver
    def compute_time_since_maneuver(group):
        result = []
        counter = 0
        for is_man in group['is_maneuvering']:
            if is_man:
                counter = 0
            else:
                counter += 1
            result.append(counter)
        return pd.Series(result, index=group.index)
    
    df['time_since_maneuver'] = df.groupby('vessel_id').apply(
        compute_time_since_maneuver
    ).reset_index(level=0, drop=True)
    
    # 8. Cumulative distance (rolling sum over window)
    df['cumul_distance'] = df.groupby('vessel_id')['distance_step'].transform(
        lambda x: x.rolling(window, min_periods=1).sum()
    ).fillna(0)
    
    print(f"Added enhanced features:")
    print(f"  - acceleration (speed change rate)")
    print(f"  - turn_rate (course change rate)")
    print(f"  - speed_variance (rolling std)")
    print(f"  - course_variance (rolling std)")
    print(f"  - time_since_maneuver (timesteps)")
    print(f"  - cumul_distance (rolling sum)")
    
    # Drop temporary columns
    df = df.drop(columns=['time_delta', 'speed_change', 'course_change', 
                          'distance_step', 'course_sin_var', 'course_cos_var',
                          'is_maneuvering'])
    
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


def normalize_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Normalize features using train set statistics (z-score)."""
    norm_stats = {}
    
    for col in feature_cols:
        # Compute stats on train set only
        mean = train_df[col].mean()
        std = train_df[col].std()
        
        if std < 1e-6:  # Avoid division by zero
            std = 1.0
        
        norm_stats[col] = (float(mean), float(std))
        
        # Apply normalization
        train_df[col] = (train_df[col] - mean) / std
        val_df[col] = (val_df[col] - mean) / std
        test_df[col] = (test_df[col] - mean) / std
    
    return train_df, val_df, test_df, norm_stats


def create_windows_multistep_for_vessel(
    vessel_df: pd.DataFrame,
    seq_len: int,
    horizon: int,
    feature_cols: List[str],
    target_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding windows for multi-step prediction for a single vessel."""
    vessel_df = vessel_df.sort_values('t').reset_index(drop=True)
    n = len(vessel_df)
    
    X_list, y_list, t_list = [], [], []
    
    for i in range(n - seq_len - horizon + 1):
        # Input window
        X_window = vessel_df.iloc[i:i+seq_len][feature_cols].values
        
        # Target horizon
        y_horizon = vessel_df.iloc[i+seq_len:i+seq_len+horizon][target_cols].values
        
        # Timestamps
        t_window = vessel_df.iloc[i+seq_len+horizon-1]['t']
        
        if len(y_horizon) == horizon:
            X_list.append(X_window)
            y_list.append(y_horizon)
            t_list.append(t_window)
    
    if len(X_list) == 0:
        return np.array([]), np.array([]), np.array([])
    
    return np.array(X_list), np.array(y_list), np.array(t_list)


def main():
    parser = argparse.ArgumentParser(description="Create enhanced multi-step windows with derived features")
    parser.add_argument('--seq-len', type=int, default=10, help='Input sequence length')
    parser.add_argument('--horizon', type=int, default=6, help='Prediction horizon (future steps)')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Train split ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    print("="*70)
    print("ENHANCED MULTI-STEP WINDOW CREATION")
    print("="*70)
    print(f"\nSequence length: {args.seq_len}")
    print(f"Prediction horizon: {args.horizon}")
    print(f"Split: {args.train_ratio}/{args.val_ratio}/{1-args.train_ratio-args.val_ratio}")
    
    # Load and clean data
    data_path = os.path.join("data", "raw", "vessel_positions.csv")
    df = load_and_clean_data(data_path)
    
    # Add enhanced features
    df = add_enhanced_features(df)
    
    # Define feature and target columns
    feature_cols = [
        'lon', 'lat',
        'sin_course', 'cos_course',
        'sin_heading', 'cos_heading',
        'speed',
        'acceleration',        # NEW
        'turn_rate',           # NEW
        'speed_variance',      # NEW
        'course_variance',     # NEW
        'time_since_maneuver', # NEW
        'cumul_distance'       # NEW
    ]
    
    target_cols = [
        'lon', 'lat',
        'speed',
        'sin_course', 'cos_course'
    ]
    
    print(f"\nInput features ({len(feature_cols)}): {feature_cols}")
    print(f"Target features ({len(target_cols)}): {target_cols}")
    
    # Split by vessel ID
    vessel_ids = df['vessel_id'].unique()
    train_ids, val_ids, test_ids = split_vessels(
        vessel_ids, args.train_ratio, args.val_ratio, args.seed
    )
    
    print(f"\nVessel split:")
    print(f"  Train: {len(train_ids)} vessels")
    print(f"  Val:   {len(val_ids)} vessels")
    print(f"  Test:  {len(test_ids)} vessels")
    
    # Split dataframes
    train_df = df[df['vessel_id'].isin(train_ids)].copy()
    val_df = df[df['vessel_id'].isin(val_ids)].copy()
    test_df = df[df['vessel_id'].isin(test_ids)].copy()
    
    # Normalize features
    print("\nNormalizing features (z-score using train stats)...")
    train_df, val_df, test_df, norm_stats = normalize_features(
        train_df, val_df, test_df, feature_cols
    )
    
    # Create windows
    print("\nCreating sliding windows...")
    splits = {'train': train_df, 'val': val_df, 'test': test_df}
    results = {}
    
    for split_name, split_df in splits.items():
        X_all, y_all, t_all = [], [], []
        vessel_ids_all = []
        
        for vessel_id in split_df['vessel_id'].unique():
            vessel_data = split_df[split_df['vessel_id'] == vessel_id]
            X, y, t = create_windows_multistep_for_vessel(
                vessel_data, args.seq_len, args.horizon, feature_cols, target_cols
            )
            
            if len(X) > 0:
                X_all.append(X)
                y_all.append(y)
                t_all.extend(t)
                vessel_ids_all.extend([vessel_id] * len(X))
        
        if X_all:
            results[split_name] = {
                'X': np.vstack(X_all),
                'y': np.vstack(y_all),
                't': np.array(t_all),
                'vessel_ids': np.array(vessel_ids_all)
            }
            print(f"  {split_name:5s}: {results[split_name]['X'].shape[0]:6,} windows")
    
    # Save to disk
    output_dir = os.path.join("data", "processed")
    os.makedirs(output_dir, exist_ok=True)
    
    suffix = f"_enhanced_seq{args.seq_len}_h{args.horizon}"
    
    for split_name, data in results.items():
        np.save(os.path.join(output_dir, f'X_{split_name}{suffix}.npy'), data['X'])
        np.save(os.path.join(output_dir, f'y_{split_name}{suffix}.npy'), data['y'])
        np.save(os.path.join(output_dir, f't_{split_name}{suffix}.npy'), data['t'])
        np.save(os.path.join(output_dir, f'vessel_ids_{split_name}{suffix}.npy'), data['vessel_ids'])
    
    # Save metadata
    metadata = {
        'seq_len': args.seq_len,
        'horizon': args.horizon,
        'feature_cols': feature_cols,
        'target_cols': target_cols,
        'norm_stats': norm_stats,
        'train_ratio': args.train_ratio,
        'val_ratio': args.val_ratio,
        'seed': args.seed,
        'n_features': len(feature_cols),
        'n_targets': len(target_cols)
    }
    
    metadata_path = os.path.join(output_dir, f'metadata{suffix}.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSaved to {output_dir}/")
    print(f"  X_{{split}}{suffix}.npy")
    print(f"  y_{{split}}{suffix}.npy")
    print(f"  metadata{suffix}.json")
    
    print("\n" + "="*70)
    print("FEATURE SUMMARY")
    print("="*70)
    print(f"\nOriginal features: 7")
    print(f"Enhanced features: {len(feature_cols)} (+{len(feature_cols)-7} new)")
    print(f"\nNew features added:")
    print(f"  1. acceleration - Rate of speed change")
    print(f"  2. turn_rate - Rate of course change")
    print(f"  3. speed_variance - Speed variability indicator")
    print(f"  4. course_variance - Course variability indicator")
    print(f"  5. time_since_maneuver - Timesteps since last maneuver")
    print(f"  6. cumul_distance - Recent distance traveled")
    print("\n" + "="*70)
    print("NEXT STEP: Train with enhanced features")
    print("="*70)
    print(f"\npython src/train_seq2seq.py --seq-len {args.seq_len} --horizon {args.horizon} \\")
    print(f"       --data-suffix _enhanced_seq{args.seq_len}_h{args.horizon}")


if __name__ == "__main__":
    main()
