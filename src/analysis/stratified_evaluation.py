"""
Stratified Evaluation: Compare baselines on constant vs maneuvering segments

This script addresses the supervisor's key question:
"WHERE does the kinematic baseline work well vs WHERE does it fail?"
"WHERE does LSTM beat kinematic, and WHERE does it fail?"

The hypothesis (from supervisor):
- Kinematic baseline: Good at beginning of trajectory and during constant velocity
- LSTM: Should be better when vessel is maneuvering (changing speed/course)

Run with: python src/analysis/stratified_evaluation.py --seq-len 10 --horizon 6
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from typing import Dict, Tuple, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.kinematic_baseline import KinematicBaseline
from src.models.lstm_seq2seq import LSTMSeq2Seq
from src.utils_geo import haversine_distance, sincos_to_degrees, angular_error_degrees


def load_multistep_data(seq_len: int, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    """Load preprocessed multi-step windows."""
    path = os.path.join("data", "processed", f"windows_seq{seq_len}_h{horizon}_test.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Test data not found: {path}\n"
            f"Run: python -m src.data.make_windows_multistep --seq-len {seq_len} --horizon {horizon}"
        )
    
    data = np.load(path)
    return data['X'], data['Y']


def load_raw_data() -> pd.DataFrame:
    """Load raw data for motion pattern analysis."""
    path = os.path.join("data", "raw", "vessel_positions.csv")
    df = pd.read_csv(path)
    df = df.sort_values(['vessel_id', 't']).reset_index(drop=True)
    return df


def classify_window_motion_type(
    X: np.ndarray,  # (seq_len, n_features)
    course_sin_idx: int = 2,
    course_cos_idx: int = 3,
    speed_idx: int = 6
) -> str:
    """
    Classify a single input window as 'constant' or 'maneuvering'.
    
    We look at the input sequence and check if the vessel was 
    maintaining constant speed/course, or maneuvering.
    """
    # Extract speed and course from the window
    speeds = X[:, speed_idx]
    course_sin = X[:, course_sin_idx]
    course_cos = X[:, course_cos_idx]
    
    # Convert sin/cos back to angles for analysis
    courses = np.degrees(np.arctan2(course_sin, course_cos)) % 360
    
    # Compute changes
    speed_changes = np.abs(np.diff(speeds))
    
    # For course, handle circularity
    course_changes = np.abs(np.diff(courses))
    course_changes = np.minimum(course_changes, 360 - course_changes)
    
    # Thresholds (in normalized space - may need adjustment)
    # Since speed is normalized, use relative threshold
    max_speed_change = speed_changes.max()
    max_course_change = course_changes.max()
    
    # If mostly straight and constant speed
    if max_course_change < 10 and max_speed_change < 0.5:  # Adjust based on normalization
        return 'constant'
    else:
        return 'maneuvering'


def classify_target_motion_type(
    Y: np.ndarray,  # (horizon, n_features)
    course_sin_idx: int = 2,
    course_cos_idx: int = 3,
    speed_idx: int = 6
) -> str:
    """
    Classify what happens during the prediction horizon.
    
    This tells us if the vessel WILL maneuver vs continue straight.
    """
    speeds = Y[:, speed_idx]
    course_sin = Y[:, course_sin_idx]
    course_cos = Y[:, course_cos_idx]
    
    courses = np.degrees(np.arctan2(course_sin, course_cos)) % 360
    
    speed_changes = np.abs(np.diff(speeds))
    course_changes = np.abs(np.diff(courses))
    course_changes = np.minimum(course_changes, 360 - course_changes)
    
    max_speed_change = speed_changes.max() if len(speed_changes) > 0 else 0
    max_course_change = course_changes.max() if len(course_changes) > 0 else 0
    
    if max_course_change < 10 and max_speed_change < 0.5:
        return 'constant'
    else:
        return 'maneuvering'


def evaluate_predictions(
    pred: np.ndarray,  # (horizon, n_features)
    target: np.ndarray,  # (horizon, n_features)
    norm_stats: dict = None
) -> Dict:
    """
    Compute evaluation metrics for a single prediction.
    """
    # For now, compute position error at each horizon step
    # Features: lon, lat, course_sin, course_cos, head_sin, head_cos, speed
    
    errors = []
    for h in range(len(pred)):
        # Position error (using normalized lon/lat for now)
        lon_err = (pred[h, 0] - target[h, 0]) ** 2
        lat_err = (pred[h, 1] - target[h, 1]) ** 2
        pos_err = np.sqrt(lon_err + lat_err)
        errors.append(pos_err)
    
    return {
        'ade': np.mean(errors),  # Average displacement error
        'fde': errors[-1] if len(errors) > 0 else 0,  # Final displacement error
        'per_step_errors': errors
    }


def load_model_and_evaluate(
    X: np.ndarray,
    Y: np.ndarray,
    model_path: str,
    seq_len: int,
    horizon: int,
    device: str = 'cpu'
) -> np.ndarray:
    """Load trained LSTM Seq2Seq and get predictions."""
    n_features = X.shape[-1]
    
    model = LSTMSeq2Seq(
        input_size=n_features,
        hidden_size=128,
        output_size=n_features,
        num_layers=2,
        horizon=horizon,
        dropout=0.2
    )
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    else:
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X).to(device)
        predictions = model(X_tensor)  # (N, horizon, n_features)
    
    return predictions.numpy()


def kinematic_predict_multistep(X: np.ndarray, horizon: int) -> np.ndarray:
    """
    Constant velocity prediction for multi-step.
    Uses last known state and propagates forward.
    """
    # X: (N, seq_len, n_features)
    # Features: lon, lat, course_sin, course_cos, head_sin, head_cos, speed
    N = X.shape[0]
    n_features = X.shape[-1]
    
    predictions = np.zeros((N, horizon, n_features))
    
    for i in range(N):
        # Last known state
        last = X[i, -1, :]  # (n_features,)
        lon, lat = last[0], last[1]
        course_sin, course_cos = last[2], last[3]
        head_sin, head_cos = last[4], last[5]
        speed = last[6]
        
        # Propagate forward (constant velocity)
        course_rad = np.arctan2(course_sin, course_cos)
        
        for h in range(horizon):
            # Simple propagation (assuming normalized values)
            # This is a simplified version - actual implementation uses haversine
            delta_lon = speed * np.sin(course_rad) * 0.001  # Scaling factor
            delta_lat = speed * np.cos(course_rad) * 0.001
            
            lon = lon + delta_lon
            lat = lat + delta_lat
            
            predictions[i, h, 0] = lon
            predictions[i, h, 1] = lat
            predictions[i, h, 2] = course_sin  # Assume constant
            predictions[i, h, 3] = course_cos
            predictions[i, h, 4] = head_sin
            predictions[i, h, 5] = head_cos
            predictions[i, h, 6] = speed
    
    return predictions


def stratified_analysis(
    X: np.ndarray,
    Y: np.ndarray,
    lstm_pred: np.ndarray,
    kinem_pred: np.ndarray
) -> Dict:
    """
    Analyze model performance stratified by motion type.
    """
    N = X.shape[0]
    
    results = {
        'constant_input': {'lstm_ade': [], 'lstm_fde': [], 'kinem_ade': [], 'kinem_fde': []},
        'maneuvering_input': {'lstm_ade': [], 'lstm_fde': [], 'kinem_ade': [], 'kinem_fde': []},
        'constant_target': {'lstm_ade': [], 'lstm_fde': [], 'kinem_ade': [], 'kinem_fde': []},
        'maneuvering_target': {'lstm_ade': [], 'lstm_fde': [], 'kinem_ade': [], 'kinem_fde': []},
    }
    
    per_step_results = {
        'constant': {'lstm': [], 'kinem': []},
        'maneuvering': {'lstm': [], 'kinem': []}
    }
    
    for i in range(N):
        input_type = classify_window_motion_type(X[i])
        target_type = classify_target_motion_type(Y[i])
        
        lstm_metrics = evaluate_predictions(lstm_pred[i], Y[i])
        kinem_metrics = evaluate_predictions(kinem_pred[i], Y[i])
        
        # By input motion type
        key = f'{input_type}_input'
        results[key]['lstm_ade'].append(lstm_metrics['ade'])
        results[key]['lstm_fde'].append(lstm_metrics['fde'])
        results[key]['kinem_ade'].append(kinem_metrics['ade'])
        results[key]['kinem_fde'].append(kinem_metrics['fde'])
        
        # By target motion type (what happens during prediction)
        key = f'{target_type}_target'
        results[key]['lstm_ade'].append(lstm_metrics['ade'])
        results[key]['lstm_fde'].append(lstm_metrics['fde'])
        results[key]['kinem_ade'].append(kinem_metrics['ade'])
        results[key]['kinem_fde'].append(kinem_metrics['fde'])
        
        # Per-step analysis
        per_step_results[target_type]['lstm'].append(lstm_metrics['per_step_errors'])
        per_step_results[target_type]['kinem'].append(kinem_metrics['per_step_errors'])
    
    return results, per_step_results


def print_stratified_results(results: Dict, per_step: Dict, horizon: int):
    """Print detailed stratified analysis."""
    print("\n" + "="*80)
    print("STRATIFIED EVALUATION RESULTS")
    print("="*80)
    
    print("\n" + "-"*80)
    print("BY INPUT SEQUENCE MOTION TYPE (what happened BEFORE prediction)")
    print("-"*80)
    print("\nIf input was CONSTANT VELOCITY:")
    r = results['constant_input']
    print(f"  Samples: {len(r['lstm_ade'])}")
    if len(r['lstm_ade']) > 0:
        print(f"  LSTM     - ADE: {np.mean(r['lstm_ade']):.4f}, FDE: {np.mean(r['lstm_fde']):.4f}")
        print(f"  Kinematic - ADE: {np.mean(r['kinem_ade']):.4f}, FDE: {np.mean(r['kinem_fde']):.4f}")
        lstm_better = np.mean(r['kinem_ade']) - np.mean(r['lstm_ade'])
        print(f"  LSTM advantage: {lstm_better:.4f} {'✓' if lstm_better > 0 else '✗'}")
    
    print("\nIf input was MANEUVERING:")
    r = results['maneuvering_input']
    print(f"  Samples: {len(r['lstm_ade'])}")
    if len(r['lstm_ade']) > 0:
        print(f"  LSTM     - ADE: {np.mean(r['lstm_ade']):.4f}, FDE: {np.mean(r['lstm_fde']):.4f}")
        print(f"  Kinematic - ADE: {np.mean(r['kinem_ade']):.4f}, FDE: {np.mean(r['kinem_fde']):.4f}")
        lstm_better = np.mean(r['kinem_ade']) - np.mean(r['lstm_ade'])
        print(f"  LSTM advantage: {lstm_better:.4f} {'✓' if lstm_better > 0 else '✗'}")
    
    print("\n" + "-"*80)
    print("BY TARGET MOTION TYPE (what happens DURING prediction horizon)")
    print("-"*80)
    print("\nIf vessel CONTINUES CONSTANT:")
    r = results['constant_target']
    print(f"  Samples: {len(r['lstm_ade'])}")
    if len(r['lstm_ade']) > 0:
        print(f"  LSTM     - ADE: {np.mean(r['lstm_ade']):.4f}, FDE: {np.mean(r['lstm_fde']):.4f}")
        print(f"  Kinematic - ADE: {np.mean(r['kinem_ade']):.4f}, FDE: {np.mean(r['kinem_fde']):.4f}")
        lstm_better = np.mean(r['kinem_ade']) - np.mean(r['lstm_ade'])
        print(f"  LSTM advantage: {lstm_better:.4f} {'✓' if lstm_better > 0 else '✗'}")
    
    print("\nIf vessel MANEUVERS during prediction:")
    r = results['maneuvering_target']
    print(f"  Samples: {len(r['lstm_ade'])}")
    if len(r['lstm_ade']) > 0:
        print(f"  LSTM     - ADE: {np.mean(r['lstm_ade']):.4f}, FDE: {np.mean(r['lstm_fde']):.4f}")
        print(f"  Kinematic - ADE: {np.mean(r['kinem_ade']):.4f}, FDE: {np.mean(r['kinem_fde']):.4f}")
        lstm_better = np.mean(r['kinem_ade']) - np.mean(r['lstm_ade'])
        print(f"  LSTM advantage: {lstm_better:.4f} {'✓' if lstm_better > 0 else '✗'}")
    
    # Per-step analysis
    print("\n" + "-"*80)
    print("PER-HORIZON-STEP ANALYSIS (error growth over prediction steps)")
    print("-"*80)
    
    print("\nConstant velocity targets (step-by-step error):")
    if per_step['constant']['lstm']:
        lstm_arr = np.array(per_step['constant']['lstm'])
        kinem_arr = np.array(per_step['constant']['kinem'])
        print("  Step:", end="")
        for h in range(horizon):
            print(f"    t+{h+1}", end="")
        print("\n  LSTM:", end="")
        for h in range(min(horizon, lstm_arr.shape[1])):
            print(f"  {np.mean(lstm_arr[:, h]):.4f}", end="")
        print("\n  Kinem:", end="")
        for h in range(min(horizon, kinem_arr.shape[1])):
            print(f"  {np.mean(kinem_arr[:, h]):.4f}", end="")
        print()
    
    print("\nManeuvering targets (step-by-step error):")
    if per_step['maneuvering']['lstm']:
        lstm_arr = np.array(per_step['maneuvering']['lstm'])
        kinem_arr = np.array(per_step['maneuvering']['kinem'])
        print("  Step:", end="")
        for h in range(horizon):
            print(f"    t+{h+1}", end="")
        print("\n  LSTM:", end="")
        for h in range(min(horizon, lstm_arr.shape[1])):
            print(f"  {np.mean(lstm_arr[:, h]):.4f}", end="")
        print("\n  Kinem:", end="")
        for h in range(min(horizon, kinem_arr.shape[1])):
            print(f"  {np.mean(kinem_arr[:, h]):.4f}", end="")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq-len', type=int, default=10)
    parser.add_argument('--horizon', type=int, default=6)
    args = parser.parse_args()
    
    print("="*80)
    print("STRATIFIED EVALUATION: Where do models fail?")
    print("="*80)
    print(f"\nSequence length: {args.seq_len}")
    print(f"Prediction horizon: {args.horizon}")
    
    # Load test data
    print("\nLoading test data...")
    X_test, Y_test = load_multistep_data(args.seq_len, args.horizon)
    print(f"Test samples: {len(X_test)}")
    
    # Load LSTM predictions
    model_path = os.path.join("logs", f"lstm_seq2seq_seq{args.seq_len}_h{args.horizon}.pt")
    
    if os.path.exists(model_path):
        print("\nGenerating LSTM predictions...")
        lstm_pred = load_model_and_evaluate(
            X_test, Y_test, model_path, args.seq_len, args.horizon
        )
    else:
        print(f"\n⚠️  Model not found: {model_path}")
        print("Using dummy predictions for LSTM (run training first)")
        lstm_pred = np.zeros_like(Y_test)
    
    # Kinematic predictions
    print("Generating kinematic predictions...")
    kinem_pred = kinematic_predict_multistep(X_test, args.horizon)
    
    # Stratified analysis
    print("\nAnalyzing by motion type...")
    results, per_step = stratified_analysis(X_test, Y_test, lstm_pred, kinem_pred)
    
    # Print results
    print_stratified_results(results, per_step, args.horizon)
    
    # Key insights
    print("\n" + "="*80)
    print("KEY INSIGHTS FOR SUPERVISOR DISCUSSION")
    print("="*80)
    print("""
Based on the stratified analysis:

1. IF kinematic beats LSTM on constant-velocity targets:
   → This is EXPECTED. Don't worry about it.
   → Focus on improving LSTM for maneuvering cases.

2. IF kinematic beats LSTM on maneuvering targets:
   → This is a PROBLEM. The LSTM isn't learning useful patterns.
   → Consider: Better features, longer training, different architecture.

3. IF LSTM errors grow faster than kinematic at later steps:
   → This indicates the "long history problem" supervisor mentioned.
   → Consider: Rewiring strategy, attention mechanism, or CNN baseline.

4. NEXT STEPS:
   - If constant-velocity dominates (>70%): Stratify your reported metrics!
   - If LSTM fails on maneuvering: Add more features or try CNN baseline.
""")


if __name__ == "__main__":
    main()
