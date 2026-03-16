"""
Diagnostic Analysis: Understanding Data Bias and Model Failures

This script addresses supervisor feedback:
1. Check if data has "constant velocity bias" (vessels mostly moving straight)
2. Analyze WHERE kinematic vs LSTM baselines fail
3. Segment data by motion patterns (constant vs maneuvering)

Run with: python src/analysis/diagnose_data_bias.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def load_raw_data() -> pd.DataFrame:
    """Load the raw vessel positions data."""
    path = os.path.join("data", "raw", "vessel_positions.csv")
    df = pd.read_csv(path)
    df = df.sort_values(['vessel_id', 't']).reset_index(drop=True)
    return df


def compute_motion_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute motion features per observation to understand vessel behavior.
    
    Features:
    - speed_change: absolute change in speed from previous step
    - course_change: angular change in course from previous step
    - is_constant_velocity: flag if vessel is moving with minimal changes
    """
    df = df.copy()
    
    # Compute changes within each vessel
    df['speed_change'] = df.groupby('vessel_id')['speed'].diff().abs()
    df['course_change'] = df.groupby('vessel_id')['course'].diff().abs()
    
    # Handle circular course (e.g., 359 -> 1 should be 2 degrees, not 358)
    df['course_change'] = df['course_change'].apply(
        lambda x: min(x, 360 - x) if pd.notna(x) else np.nan
    )
    
    # Time gap
    df['time_gap_s'] = df.groupby('vessel_id')['t'].diff() / 1000.0
    
    # Define "constant velocity" threshold
    # Speed change < 1 knot AND course change < 5 degrees
    SPEED_THRESHOLD = 1.0  # knots
    COURSE_THRESHOLD = 5.0  # degrees
    
    df['is_constant_velocity'] = (
        (df['speed_change'] < SPEED_THRESHOLD) & 
        (df['course_change'] < COURSE_THRESHOLD)
    ).fillna(False)
    
    # Categorize motion type
    df['motion_type'] = 'unknown'
    df.loc[df['is_constant_velocity'], 'motion_type'] = 'constant'
    df.loc[~df['is_constant_velocity'] & df['speed_change'].notna(), 'motion_type'] = 'maneuvering'
    
    return df


def analyze_constant_velocity_bias(df: pd.DataFrame) -> Dict:
    """
    Analyze what fraction of the data is "constant velocity" motion.
    
    This addresses the supervisor's concern about majority bias.
    """
    # Filter to valid observations (with computed changes)
    valid = df[df['motion_type'] != 'unknown']
    
    total = len(valid)
    constant = (valid['motion_type'] == 'constant').sum()
    maneuvering = (valid['motion_type'] == 'maneuvering').sum()
    
    results = {
        'total_transitions': total,
        'constant_velocity_count': constant,
        'maneuvering_count': maneuvering,
        'constant_velocity_pct': 100.0 * constant / total if total > 0 else 0,
        'maneuvering_pct': 100.0 * maneuvering / total if total > 0 else 0,
    }
    
    return results


def analyze_speed_distribution(df: pd.DataFrame) -> Dict:
    """Analyze speed patterns in the data."""
    results = {
        'speed_mean': df['speed'].mean(),
        'speed_std': df['speed'].std(),
        'speed_min': df['speed'].min(),
        'speed_max': df['speed'].max(),
        'speed_median': df['speed'].median(),
    }
    
    # Speed change statistics
    valid_changes = df['speed_change'].dropna()
    results['speed_change_mean'] = valid_changes.mean()
    results['speed_change_std'] = valid_changes.std()
    results['speed_change_median'] = valid_changes.median()
    results['pct_zero_speed_change'] = 100.0 * (valid_changes == 0).sum() / len(valid_changes)
    
    return results


def analyze_course_distribution(df: pd.DataFrame) -> Dict:
    """Analyze course change patterns."""
    valid_changes = df['course_change'].dropna()
    
    results = {
        'course_change_mean': valid_changes.mean(),
        'course_change_std': valid_changes.std(),
        'course_change_median': valid_changes.median(),
        'pct_straight_course': 100.0 * (valid_changes < 5).sum() / len(valid_changes),
        'pct_minor_turn': 100.0 * ((valid_changes >= 5) & (valid_changes < 15)).sum() / len(valid_changes),
        'pct_major_turn': 100.0 * (valid_changes >= 15).sum() / len(valid_changes),
    }
    
    return results


def identify_trajectory_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify contiguous segments of constant vs maneuvering motion.
    
    This is useful for the "rewiring" idea - clustering similar steps.
    """
    df = df.copy()
    
    # Create segment ID when motion type changes
    df['segment_change'] = (df['motion_type'] != df['motion_type'].shift()) | \
                           (df['vessel_id'] != df['vessel_id'].shift())
    df['segment_id'] = df['segment_change'].cumsum()
    
    return df


def analyze_segment_lengths(df: pd.DataFrame) -> Dict:
    """Analyze the length of constant-velocity vs maneuvering segments."""
    segments = df.groupby(['vessel_id', 'segment_id', 'motion_type']).size().reset_index(name='length')
    
    constant_segs = segments[segments['motion_type'] == 'constant']['length']
    maneuver_segs = segments[segments['motion_type'] == 'maneuvering']['length']
    
    results = {
        'n_constant_segments': len(constant_segs),
        'n_maneuvering_segments': len(maneuver_segs),
        'constant_segment_mean_length': constant_segs.mean() if len(constant_segs) > 0 else 0,
        'constant_segment_max_length': constant_segs.max() if len(constant_segs) > 0 else 0,
        'maneuvering_segment_mean_length': maneuver_segs.mean() if len(maneuver_segs) > 0 else 0,
        'maneuvering_segment_max_length': maneuver_segs.max() if len(maneuver_segs) > 0 else 0,
    }
    
    return results


def create_diagnostic_plots(df: pd.DataFrame, output_dir: str):
    """Create visualization plots for the diagnostic analysis."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Speed change distribution
    ax = axes[0, 0]
    valid_speed_change = df['speed_change'].dropna()
    ax.hist(valid_speed_change, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(valid_speed_change.median(), color='red', linestyle='--', 
               label=f'Median: {valid_speed_change.median():.2f}')
    ax.set_xlabel('Speed Change (knots)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Speed Changes Between Steps')
    ax.legend()
    ax.set_xlim(0, 10)  # Focus on typical range
    
    # 2. Course change distribution
    ax = axes[0, 1]
    valid_course_change = df['course_change'].dropna()
    ax.hist(valid_course_change, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(valid_course_change.median(), color='red', linestyle='--',
               label=f'Median: {valid_course_change.median():.2f}°')
    ax.set_xlabel('Course Change (degrees)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Course Changes Between Steps')
    ax.legend()
    ax.set_xlim(0, 45)  # Focus on typical range
    
    # 3. Motion type pie chart
    ax = axes[1, 0]
    valid = df[df['motion_type'] != 'unknown']
    motion_counts = valid['motion_type'].value_counts()
    colors = ['#2ecc71', '#e74c3c']  # green for constant, red for maneuvering
    ax.pie(motion_counts.values, labels=motion_counts.index, autopct='%1.1f%%',
           colors=colors, startangle=90)
    ax.set_title('Motion Type Distribution\n(Constant vs Maneuvering)')
    
    # 4. Segment length distribution
    ax = axes[1, 1]
    df_seg = identify_trajectory_segments(df)
    segments = df_seg.groupby(['vessel_id', 'segment_id', 'motion_type']).size().reset_index(name='length')
    
    constant_segs = segments[segments['motion_type'] == 'constant']['length']
    maneuver_segs = segments[segments['motion_type'] == 'maneuvering']['length']
    
    ax.hist(constant_segs, bins=30, alpha=0.7, label=f'Constant (n={len(constant_segs)})', color='#2ecc71')
    ax.hist(maneuver_segs, bins=30, alpha=0.7, label=f'Maneuvering (n={len(maneuver_segs)})', color='#e74c3c')
    ax.set_xlabel('Segment Length (timesteps)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Segment Lengths')
    ax.legend()
    ax.set_xlim(0, 50)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'data_bias_analysis.png'), dpi=150)
    plt.close()
    
    print(f"Saved diagnostic plots to {output_dir}/data_bias_analysis.png")


def main():
    print("="*70)
    print("DIAGNOSTIC ANALYSIS: Data Bias & Motion Patterns")
    print("="*70)
    print("\nThis addresses supervisor feedback about 'constant velocity bias'")
    print("and understanding where models might fail.\n")
    
    # Load and process data
    print("Loading data...")
    df = load_raw_data()
    print(f"Loaded {len(df):,} observations from {df['vessel_id'].nunique()} vessels\n")
    
    # Compute motion features
    print("Computing motion features...")
    df = compute_motion_features(df)
    df = identify_trajectory_segments(df)
    
    # Analysis 1: Constant velocity bias
    print("\n" + "="*70)
    print("1. CONSTANT VELOCITY BIAS ANALYSIS")
    print("="*70)
    bias_results = analyze_constant_velocity_bias(df)
    print(f"\nTotal transitions analyzed: {bias_results['total_transitions']:,}")
    print(f"\n⚠️  CONSTANT VELOCITY: {bias_results['constant_velocity_pct']:.1f}% of data")
    print(f"    (speed change < 1 knot AND course change < 5°)")
    print(f"\n   MANEUVERING:       {bias_results['maneuvering_pct']:.1f}% of data")
    print(f"    (speed or course changing significantly)")
    
    if bias_results['constant_velocity_pct'] > 70:
        print("\n⚠️  WARNING: High constant-velocity bias detected!")
        print("   This means the kinematic baseline will perform well on MOST data,")
        print("   and LSTM improvements will only show on the minority (maneuvering) cases.")
        print("   Consider: Stratified evaluation on constant vs maneuvering segments.")
    
    # Analysis 2: Speed distribution
    print("\n" + "="*70)
    print("2. SPEED PATTERN ANALYSIS")
    print("="*70)
    speed_results = analyze_speed_distribution(df)
    print(f"\nSpeed statistics:")
    print(f"  Range: {speed_results['speed_min']:.0f} - {speed_results['speed_max']:.0f} knots")
    print(f"  Mean:  {speed_results['speed_mean']:.1f} ± {speed_results['speed_std']:.1f} knots")
    print(f"\nSpeed change between steps:")
    print(f"  Mean:   {speed_results['speed_change_mean']:.2f} knots")
    print(f"  Median: {speed_results['speed_change_median']:.2f} knots")
    print(f"  Zero change: {speed_results['pct_zero_speed_change']:.1f}% of transitions")
    
    # Analysis 3: Course distribution
    print("\n" + "="*70)
    print("3. COURSE CHANGE ANALYSIS")
    print("="*70)
    course_results = analyze_course_distribution(df)
    print(f"\nCourse change between steps:")
    print(f"  Mean:   {course_results['course_change_mean']:.2f}°")
    print(f"  Median: {course_results['course_change_median']:.2f}°")
    print(f"\nCourse change categories:")
    print(f"  Straight (< 5°):    {course_results['pct_straight_course']:.1f}%")
    print(f"  Minor turn (5-15°): {course_results['pct_minor_turn']:.1f}%")
    print(f"  Major turn (> 15°): {course_results['pct_major_turn']:.1f}%")
    
    # Analysis 4: Segment analysis
    print("\n" + "="*70)
    print("4. TRAJECTORY SEGMENT ANALYSIS")
    print("="*70)
    print("\nThis is relevant for the 'rewiring' idea - clustering constant segments.")
    seg_results = analyze_segment_lengths(df)
    print(f"\nConstant velocity segments:")
    print(f"  Count: {seg_results['n_constant_segments']}")
    print(f"  Mean length: {seg_results['constant_segment_mean_length']:.1f} timesteps")
    print(f"  Max length:  {seg_results['constant_segment_max_length']} timesteps")
    print(f"\nManeuvering segments:")
    print(f"  Count: {seg_results['n_maneuvering_segments']}")
    print(f"  Mean length: {seg_results['maneuvering_segment_mean_length']:.1f} timesteps")
    print(f"  Max length:  {seg_results['maneuvering_segment_max_length']} timesteps")
    
    # Create plots
    print("\n" + "="*70)
    print("5. GENERATING DIAGNOSTIC PLOTS")
    print("="*70)
    create_diagnostic_plots(df, os.path.join("logs", "diagnostics"))
    
    # Summary recommendations
    print("\n" + "="*70)
    print("RECOMMENDATIONS BASED ON ANALYSIS")
    print("="*70)
    print("""
1. STRATIFIED EVALUATION (High Priority):
   - Evaluate models separately on 'constant' vs 'maneuvering' segments
   - The kinematic baseline will dominate on constant segments
   - LSTM should beat kinematic on maneuvering segments (if it doesn't, fix it!)

2. REWIRING STRATEGY FOR LSTM:
   - Long constant-velocity segments can be compressed to (start, end) pairs
   - This reduces sequence length while preserving key information
   - Implement: Cluster consecutive constant-velocity steps

3. FEATURE ENGINEERING:
   - Add: time_since_last_maneuver
   - Add: distance_since_last_maneuver  
   - Add: acceleration (speed change / time gap)

4. NEXT STEP: Run stratified evaluation to see where each model fails.
""")
    
    print("="*70)
    print("Run: python src/analysis/stratified_evaluation.py")
    print("="*70)


if __name__ == "__main__":
    main()
