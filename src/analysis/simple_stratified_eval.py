"""
Simple Stratified Evaluation: Where do models fail?

This uses your existing evaluation results and raw data to understand:
1. Where does kinematic baseline work well vs fail?
2. Where does LSTM work well vs fail?
3. Is LSTM actually learning anything beyond constant velocity?

Run with: python src/analysis/simple_stratified_eval.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from typing import Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def load_test_data() -> Tuple[np.ndarray, np.ndarray]:
    """Load existing test data."""
    base = os.path.join("data", "processed")
    X = np.load(os.path.join(base, "X_test_multistep_h6.npy"))
    Y = np.load(os.path.join(base, "y_test_multistep_h6.npy"))
    return X, Y


def load_raw_data() -> pd.DataFrame:
    """Load raw vessel data."""
    path = os.path.join("data", "raw", "vessel_positions.csv")
    df = pd.read_csv(path)
    df = df.sort_values(['vessel_id', 't']).reset_index(drop=True)
    return df


def classify_window_motion(X: np.ndarray, threshold_speed: float = 0.3, threshold_course: float = 0.15) -> str:
    """
    Classify if input window shows constant velocity or maneuvering.
    
    Args:
        X: Input window (seq_len, n_features) - NORMALIZED
        threshold_speed: Max normalized speed change for "constant"
        threshold_course: Max change in course (sin/cos) for "constant"
    
    Returns:
        'constant' or 'maneuvering'
    """
    # Features: [lon, lat, course_sin, course_cos, head_sin, head_cos, speed]
    # Indices: [0,    1,   2,          3,           4,        5,        6]
    
    speeds = X[:, 6]
    course_sin = X[:, 2]
    course_cos = X[:, 3]
    
    # Check speed variation
    speed_changes = np.abs(np.diff(speeds))
    max_speed_change = speed_changes.max() if len(speed_changes) > 0 else 0
    
    # Check course variation (using sin/cos changes as proxy)
    course_sin_changes = np.abs(np.diff(course_sin))
    course_cos_changes = np.abs(np.diff(course_cos))
    max_course_change = max(
        course_sin_changes.max() if len(course_sin_changes) > 0 else 0,
        course_cos_changes.max() if len(course_cos_changes) > 0 else 0
    )
    
    # Classify
    if max_speed_change < threshold_speed and max_course_change < threshold_course:
        return 'constant'
    else:
        return 'maneuvering'


def classify_target_motion(Y: np.ndarray, threshold_speed: float = 0.3, threshold_course: float = 0.15) -> str:
    """
    Classify if target (future) shows constant velocity or maneuvering.
    Target has 5 features: [lon, lat, speed, sin_course, cos_course]
    """
    speeds = Y[:, 2]  # speed is index 2 in target
    course_sin = Y[:, 3]  # sin_course is index 3
    course_cos = Y[:, 4]  # cos_course is index 4
    
    speed_changes = np.abs(np.diff(speeds))
    max_speed_change = speed_changes.max() if len(speed_changes) > 0 else 0
    
    course_sin_changes = np.abs(np.diff(course_sin))
    course_cos_changes = np.abs(np.diff(course_cos))
    max_course_change = max(
        course_sin_changes.max() if len(course_sin_changes) > 0 else 0,
        course_cos_changes.max() if len(course_cos_changes) > 0 else 0
    )
    
    if max_speed_change < threshold_speed and max_course_change < threshold_course:
        return 'constant'
    else:
        return 'maneuvering'


def load_evaluation_results() -> Dict:
    """Load existing evaluation results."""
    results_path = os.path.join("logs", "multistep_eval_h6.json")
    if not os.path.exists(results_path):
        print(f"Warning: {results_path} not found")
        return None
    
    with open(results_path, 'r') as f:
        return json.load(f)


def compute_per_sample_errors(X: np.ndarray, Y: np.ndarray) -> Dict:
    """
    Compute per-sample errors by motion type.
    
    Note: This is a simplified version. For actual predictions, you'd need
    to rerun the models. Here we just categorize the test samples.
    """
    N = X.shape[0]
    
    categories = {
        'input_constant': [],
        'input_maneuvering': [],
        'target_constant': [],
        'target_maneuvering': []
    }
    
    for i in range(N):
        input_type = classify_window_motion(X[i])
        target_type = classify_target_motion(Y[i])
        
        categories[f'input_{input_type}'].append(i)
        categories[f'target_{target_type}'].append(i)
    
    # Convert to counts and percentages
    stats = {}
    for key, indices in categories.items():
        stats[key] = {
            'count': len(indices),
            'percentage': 100.0 * len(indices) / N if N > 0 else 0
        }
    
    return stats


def print_analysis(stats: Dict, eval_results: Dict):
    """Print stratified analysis."""
    print("\n" + "="*80)
    print("STRATIFIED TEST SET ANALYSIS")
    print("="*80)
    
    total = sum(s['count'] for k, s in stats.items() if k.startswith('input_'))
    
    print(f"\nTotal test samples: {total:,}")
    print("\n" + "-"*80)
    print("BY INPUT SEQUENCE MOTION TYPE (what vessel did BEFORE prediction)")
    print("-"*80)
    
    const_in = stats['input_constant']
    maneuv_in = stats['input_maneuvering']
    
    print(f"\nCONSTANT velocity input:   {const_in['count']:6,} ({const_in['percentage']:5.1f}%)")
    print(f"MANEUVERING input:         {maneuv_in['count']:6,} ({maneuv_in['percentage']:5.1f}%)")
    
    print("\n" + "-"*80)
    print("BY TARGET MOTION TYPE (what vessel WILL DO during prediction)")
    print("-"*80)
    
    const_tgt = stats['target_constant']
    maneuv_tgt = stats['target_maneuvering']
    
    print(f"\nCONSTANT velocity target:  {const_tgt['count']:6,} ({const_tgt['percentage']:5.1f}%)")
    print(f"MANEUVERING target:        {maneuv_tgt['count']:6,} ({maneuv_tgt['percentage']:5.1f}%)")
    
    print("\n" + "="*80)
    print("OVERALL MODEL PERFORMANCE (from multistep_eval_h6.json)")
    print("="*80)
    
    if eval_results:
        print("\nKinematic Baseline:")
        if 'kinematic' in eval_results:
            k = eval_results['kinematic']
            print(f"  ADE: {k['ade_m']:.1f} m")
            print(f"  FDE: {k['fde_m']:.1f} m")
        
        print("\nLSTM Seq2Seq:")
        if 'seq2seq' in eval_results:
            l = eval_results['seq2seq']
            print(f"  ADE: {l['ade_m']:.1f} m")
            print(f"  FDE: {l['fde_m']:.1f} m")
        
        if 'kinematic' in eval_results and 'seq2seq' in eval_results:
            k = eval_results['kinematic']
            l = eval_results['seq2seq']
            
            ade_improvement = k['ade_m'] - l['ade_m']
            fde_improvement = k['fde_m'] - l['fde_m']
            
            print(f"\nLSTM improvement over kinematic:")
            print(f"  ADE: {ade_improvement:+.1f} m ({100*ade_improvement/k['ade_m']:+.1f}%)")
            print(f"  FDE: {fde_improvement:+.1f} m ({100*fde_improvement/k['fde_m']:+.1f}%)")
    
    print("\n" + "="*80)
    print("KEY INSIGHTS")
    print("="*80)
    
    print(f"""
1. DATA DISTRIBUTION:
   - {const_tgt['percentage']:.1f}% of test cases have constant velocity targets
   - {maneuv_tgt['percentage']:.1f}% of test cases have maneuvering targets
   
2. INTERPRETATION:
   - If kinematic baseline ADE/FDE is good overall, it's because {const_tgt['percentage']:.1f}%
     of the data is constant velocity (easy for kinematic)
   
   - LSTM improvements should primarily show up in the {maneuv_tgt['percentage']:.1f}% maneuvering cases
   
3. WHAT THIS MEANS:
   - Overall metrics are DOMINATED by constant velocity cases
   - To properly evaluate LSTM, you need to measure performance SEPARATELY
     on the {maneuv_tgt['percentage']:.1f}% maneuvering cases
   
4. NEXT STEPS TO ANSWER SUPERVISOR'S QUESTION:
   "Is LSTM actually learning beyond constant velocity?"
   
   ✓ You need to compute ADE/FDE separately for:
     a) Constant velocity targets ({const_tgt['count']:,} samples)
     b) Maneuvering targets ({maneuv_tgt['count']:,} samples)
   
   ✓ Expected pattern:
     - Constant cases: Kinematic ≈ LSTM (both good)
     - Maneuvering cases: LSTM >> Kinematic (LSTM should be much better)
   
   ✓ If LSTM is NOT better on maneuvering cases, then it's NOT learning
     anything useful beyond constant velocity prediction!
""")
    
    print("="*80)
    print("TO GET DETAILED STRATIFIED METRICS:")
    print("="*80)
    print("""
You need to:
1. Re-run eval_multistep.py but save per-sample predictions
2. Group predictions by motion type
3. Compute metrics for each group

OR: Train on ONLY maneuvering cases to force LSTM to learn complex patterns.
""")


def main():
    print("="*80)
    print("SIMPLE STRATIFIED ANALYSIS")
    print("="*80)
    print("\nAnalyzing test set distribution by motion type...")
    
    # Load data
    print("\nLoading test data...")
    X_test, Y_test = load_test_data()
    print(f"Loaded {len(X_test):,} test samples")
    
    # Classify samples
    print("\nClassifying motion types...")
    stats = compute_per_sample_errors(X_test, Y_test)
    
    # Load evaluation results
    print("\nLoading evaluation results...")
    eval_results = load_evaluation_results()
    
    # Print analysis
    print_analysis(stats, eval_results)


if __name__ == "__main__":
    main()
