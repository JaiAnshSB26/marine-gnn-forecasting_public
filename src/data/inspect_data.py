"""
Inspect the vessel positions dataset.
Run with: python -m src.data.inspect_data
"""

import os
import pandas as pd
import numpy as np


def main():
    """Load and inspect the vessel positions dataset."""
    
    # Path to raw data
    data_path = os.path.join("data", "raw", "vessel_positions.csv")
    
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    print("\n" + "="*60)
    print("DATASET OVERVIEW")
    print("="*60)
    
    print(f"\nShape: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"\nColumns: {list(df.columns)}")
    
    print(f"\nData types:")
    print(df.dtypes)
    
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    print("\n" + "="*60)
    print("BASIC STATISTICS")
    print("="*60)
    print(df.describe())
    
    print("\n" + "="*60)
    print("MISSING VALUES")
    print("="*60)
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values!")
    
    print("\n" + "="*60)
    print("VESSEL STATISTICS")
    print("="*60)
    
    n_vessels = df['vessel_id'].nunique()
    print(f"\nNumber of unique vessels: {n_vessels}")
    
    vessel_counts = df.groupby('vessel_id').size()
    print(f"\nObservations per vessel:")
    print(f"  Min:    {vessel_counts.min()}")
    print(f"  Max:    {vessel_counts.max()}")
    print(f"  Mean:   {vessel_counts.mean():.1f}")
    print(f"  Median: {vessel_counts.median():.1f}")
    
    print(f"\nVessel IDs: {sorted(df['vessel_id'].unique())}")
    
    print("\n" + "="*60)
    print("TEMPORAL ANALYSIS")
    print("="*60)
    
    # Convert timestamp to datetime for analysis
    df['datetime'] = pd.to_datetime(df['t'], unit='ms')
    print(f"\nTime range:")
    print(f"  Start: {df['datetime'].min()}")
    print(f"  End:   {df['datetime'].max()}")
    
    # Time gaps per vessel
    df_sorted = df.sort_values(['vessel_id', 't'])
    df_sorted['time_gap_s'] = df_sorted.groupby('vessel_id')['t'].diff() / 1000.0
    
    gaps = df_sorted['time_gap_s'].dropna()
    print(f"\nTime gaps between consecutive observations (seconds):")
    print(f"  Min:    {gaps.min():.1f}")
    print(f"  Max:    {gaps.max():.1f}")
    print(f"  Mean:   {gaps.mean():.1f}")
    print(f"  Median: {gaps.median():.1f}")
    
    print("\n" + "="*60)
    print("FEATURE RANGES")
    print("="*60)
    
    print(f"\nLongitude: [{df['lon'].min():.4f}, {df['lon'].max():.4f}]")
    print(f"Latitude:  [{df['lat'].min():.4f}, {df['lat'].max():.4f}]")
    print(f"Heading:   [{df['heading'].min()}, {df['heading'].max()}] degrees")
    print(f"Course:    [{df['course'].min()}, {df['course'].max()}] degrees")
    print(f"Speed:     [{df['speed'].min()}, {df['speed'].max()}] (likely knots)")
    
    # Check for duplicates
    print("\n" + "="*60)
    print("DUPLICATE CHECK")
    print("="*60)
    
    duplicates = df.duplicated(subset=['vessel_id', 't'], keep=False).sum()
    print(f"Duplicate (vessel_id, t) pairs: {duplicates}")
    
    print("\n" + "="*60)
    print("DATA QUALITY SUMMARY")
    print("="*60)
    print(f"✓ Total observations: {len(df):,}")
    print(f"✓ Unique vessels: {n_vessels}")
    print(f"✓ Missing values: {df.isnull().sum().sum()}")
    print(f"✓ Duplicate timestamps: {duplicates}")
    print("="*60)


if __name__ == "__main__":
    main()
