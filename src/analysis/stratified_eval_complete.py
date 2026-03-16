"""
Stratified Evaluation: Model Performance by Trajectory Type

Research Question: Does LSTM advantage come from constant or maneuvering trajectories?

Run: python src/analysis/stratified_eval_complete.py
"""

import os
import sys
import json
import numpy as np
import torch
from typing import Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.lstm_seq2seq import LSTMSeq2Seq
from src.models.kinematic_baseline import KinematicBaseline
from src.utils_geo import haversine_distance
from src.metrics import evaluate_multistep_predictions


def load_test_data() -> Tuple[np.ndarray, np.ndarray]:
    """Load test data."""
    X = np.load('data/processed/X_test_multistep_h6.npy')
    y = np.load('data/processed/y_test_multistep_h6.npy')
    return X, y


def load_metadata() -> Dict:
    """Load metadata with normalization stats."""
    with open('data/processed/metadata_multistep_h6.json') as f:
        return json.load(f)


def classify_trajectory_type(window: np.ndarray, threshold_speed: float = 0.3, 
                             threshold_course: float = 0.15) -> str:
    """
    Classify trajectory as constant velocity or maneuvering.
    
    Args:
        window: (seq_len or horizon, n_features) - normalized values
        threshold_speed: Max normalized speed change for 'constant'
        threshold_course: Max sin/cos change for 'constant'
    
    Returns:
        'constant' or 'maneuvering'
    """
    # Features: [lon, lat, course_sin, course_cos, head_sin, head_cos, speed]
    speed = window[:, 6] if window.shape[1] > 6 else window[:, 2]
    course_sin = window[:, 2] if window.shape[1] > 6 else window[:, 3]
    course_cos = window[:, 3] if window.shape[1] > 6 else window[:, 4]
    
    # Compute variability
    speed_var = np.abs(np.diff(speed)).max() if len(speed) > 1 else 0
    course_sin_var = np.abs(np.diff(course_sin)).max() if len(course_sin) > 1 else 0
    course_cos_var = np.abs(np.diff(course_cos)).max() if len(course_cos) > 1 else 0
    course_var = max(course_sin_var, course_cos_var)
    
    if speed_var < threshold_speed and course_var < threshold_course:
        return 'constant'
    else:
        return 'maneuvering'


def get_kinematic_predictions(X: np.ndarray, horizon: int, norm_stats: Dict) -> np.ndarray:
    """Generate kinematic baseline predictions."""
    kinematic = KinematicBaseline(norm_stats)
    return kinematic.predict_multistep(X, horizon=horizon)


def get_lstm_predictions(X: np.ndarray, model_path: str, device: str = 'cpu') -> np.ndarray:
    """Load LSTM and generate predictions."""
    n_features = X.shape[-1]
    
    # Load checkpoint to get model args
    checkpoint = torch.load(model_path, map_location=device)
    
    model = LSTMSeq2Seq(
        input_size=n_features,
        hidden_size=128,
        output_size=5,
        num_layers=3,
        horizon=6,
        dropout=0.2
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X).to(device)
        predictions = model(X_tensor).cpu().numpy()
    
    return predictions


def compute_metrics_for_subset(pred: np.ndarray, true: np.ndarray, 
                                norm_stats: Dict) -> Dict:
    """Compute metrics for a subset of data."""
    if len(pred) == 0:
        return {'ade_m': np.nan, 'fde_m': np.nan, 'n_samples': 0}
    
    metrics = evaluate_multistep_predictions(
        pred, true,
        norm_stats['lon'][0], norm_stats['lon'][1],
        norm_stats['lat'][0], norm_stats['lat'][1],
        norm_stats['speed'][0], norm_stats['speed'][1]
    )
    metrics['n_samples'] = len(pred)
    return metrics


def main():
    print("="*80)
    print("STRATIFIED EVALUATION: Constant vs Maneuvering Trajectories")
    print("="*80)
    print("\nResearch Question: Where does LSTM beat kinematic baseline?")
    print("- On constant velocity trajectories (easy)?")
    print("- On maneuvering trajectories (hard)?")
    
    # Load data
    print("\nLoading test data...")
    X_test, y_test = load_test_data()
    metadata = load_metadata()
    print(f"Test samples: {len(X_test):,}")
    
    # Classify trajectories
    print("\nClassifying trajectories by type...")
    input_types = np.array([classify_trajectory_type(X_test[i]) for i in range(len(X_test))])
    target_types = np.array([classify_trajectory_type(y_test[i]) for i in range(len(y_test))])
    
    # Indices for each type
    const_target_idx = np.where(target_types == 'constant')[0]
    maneuv_target_idx = np.where(target_types == 'maneuvering')[0]
    
    print(f"\nTarget trajectory distribution:")
    print(f"  Constant:    {len(const_target_idx):5,} ({100*len(const_target_idx)/len(y_test):.1f}%)")
    print(f"  Maneuvering: {len(maneuv_target_idx):5,} ({100*len(maneuv_target_idx)/len(y_test):.1f}%)")
    
    # Generate predictions
    print("\n" + "-"*80)
    print("Generating predictions...")
    print("-"*80)
    
    print("  Kinematic baseline...")
    kinematic_pred = get_kinematic_predictions(X_test, horizon=6, norm_stats=metadata['norm_stats'])
    
    print("  LSTM Seq2Seq...")
    lstm_path = 'checkpoints/seq2seq_h6_best.pt'
    if not os.path.exists(lstm_path):
        print(f"    ERROR: {lstm_path} not found!")
        print("    Please train LSTM first: python src/train_seq2seq.py --horizon 6")
        return
    
    lstm_pred = get_lstm_predictions(X_test, lstm_path)
    
    # Evaluate overall
    print("\n" + "="*80)
    print("OVERALL RESULTS (All Trajectories)")
    print("="*80)
    
    kinematic_overall = compute_metrics_for_subset(kinematic_pred, y_test, metadata['norm_stats'])
    lstm_overall = compute_metrics_for_subset(lstm_pred, y_test, metadata['norm_stats'])
    
    print(f"\nKinematic Baseline:")
    print(f"  ADE: {kinematic_overall['ade_m']:7.1f} m")
    print(f"  FDE: {kinematic_overall['fde_m']:7.1f} m")
    
    print(f"\nLSTM Seq2Seq:")
    print(f"  ADE: {lstm_overall['ade_m']:7.1f} m")
    print(f"  FDE: {lstm_overall['fde_m']:7.1f} m")
    
    ade_improvement = kinematic_overall['ade_m'] - lstm_overall['ade_m']
    fde_improvement = kinematic_overall['fde_m'] - lstm_overall['fde_m']
    
    print(f"\nLSTM Improvement:")
    print(f"  ADE: {ade_improvement:+7.1f} m ({100*ade_improvement/kinematic_overall['ade_m']:+.1f}%)")
    print(f"  FDE: {fde_improvement:+7.1f} m ({100*fde_improvement/kinematic_overall['fde_m']:+.1f}%)")
    
    # Evaluate on constant velocity subset
    print("\n" + "="*80)
    print("CONSTANT VELOCITY TRAJECTORIES")
    print("="*80)
    print(f"Samples: {len(const_target_idx):,}")
    
    kinematic_const = compute_metrics_for_subset(
        kinematic_pred[const_target_idx], 
        y_test[const_target_idx], 
        metadata['norm_stats']
    )
    lstm_const = compute_metrics_for_subset(
        lstm_pred[const_target_idx], 
        y_test[const_target_idx], 
        metadata['norm_stats']
    )
    
    print(f"\nKinematic Baseline:")
    print(f"  ADE: {kinematic_const['ade_m']:7.1f} m")
    print(f"  FDE: {kinematic_const['fde_m']:7.1f} m")
    
    print(f"\nLSTM Seq2Seq:")
    print(f"  ADE: {lstm_const['ade_m']:7.1f} m")
    print(f"  FDE: {lstm_const['fde_m']:7.1f} m")
    
    ade_const_improvement = kinematic_const['ade_m'] - lstm_const['ade_m']
    fde_const_improvement = kinematic_const['fde_m'] - lstm_const['fde_m']
    
    print(f"\nLSTM Improvement:")
    print(f"  ADE: {ade_const_improvement:+7.1f} m ({100*ade_const_improvement/kinematic_const['ade_m']:+.1f}%)")
    print(f"  FDE: {fde_const_improvement:+7.1f} m ({100*fde_const_improvement/kinematic_const['fde_m']:+.1f}%)")
    
    # Evaluate on maneuvering subset
    print("\n" + "="*80)
    print("MANEUVERING TRAJECTORIES")
    print("="*80)
    print(f"Samples: {len(maneuv_target_idx):,}")
    
    kinematic_maneuv = compute_metrics_for_subset(
        kinematic_pred[maneuv_target_idx], 
        y_test[maneuv_target_idx], 
        metadata['norm_stats']
    )
    lstm_maneuv = compute_metrics_for_subset(
        lstm_pred[maneuv_target_idx], 
        y_test[maneuv_target_idx], 
        metadata['norm_stats']
    )
    
    print(f"\nKinematic Baseline:")
    print(f"  ADE: {kinematic_maneuv['ade_m']:7.1f} m")
    print(f"  FDE: {kinematic_maneuv['fde_m']:7.1f} m")
    
    print(f"\nLSTM Seq2Seq:")
    print(f"  ADE: {lstm_maneuv['ade_m']:7.1f} m")
    print(f"  FDE: {lstm_maneuv['fde_m']:7.1f} m")
    
    ade_maneuv_improvement = kinematic_maneuv['ade_m'] - lstm_maneuv['ade_m']
    fde_maneuv_improvement = kinematic_maneuv['fde_m'] - lstm_maneuv['fde_m']
    
    print(f"\nLSTM Improvement:")
    print(f"  ADE: {ade_maneuv_improvement:+7.1f} m ({100*ade_maneuv_improvement/kinematic_maneuv['ade_m']:+.1f}%)")
    print(f"  FDE: {fde_maneuv_improvement:+7.1f} m ({100*fde_maneuv_improvement/kinematic_maneuv['fde_m']:+.1f}%)")
    
    # Summary and insights
    print("\n" + "="*80)
    print("KEY INSIGHTS")
    print("="*80)
    
    print(f"\n1. Overall LSTM advantage: {ade_improvement:+.0f}m ADE, {fde_improvement:+.0f}m FDE")
    print(f"\n2. On CONSTANT trajectories:")
    print(f"   LSTM advantage: {ade_const_improvement:+.0f}m ADE, {fde_const_improvement:+.0f}m FDE")
    
    print(f"\n3. On MANEUVERING trajectories:")
    print(f"   LSTM advantage: {ade_maneuv_improvement:+.0f}m ADE, {fde_maneuv_improvement:+.0f}m FDE")
    
    print(f"\n4. Where is LSTM most valuable?")
    if abs(ade_maneuv_improvement) > abs(ade_const_improvement):
        print(f"   ✓ LSTM provides {abs(ade_maneuv_improvement)/abs(ade_const_improvement):.1f}x more ADE improvement on MANEUVERING cases")
        print(f"   → LSTM is learning complex trajectory patterns (good!)")
    else:
        print(f"   ⚠ LSTM improvement is similar on constant vs maneuvering")
        print(f"   → May need better features for complex trajectories")
    
    # Save results
    results = {
        'overall': {
            'kinematic': {'ade_m': float(kinematic_overall['ade_m']), 'fde_m': float(kinematic_overall['fde_m'])},
            'lstm': {'ade_m': float(lstm_overall['ade_m']), 'fde_m': float(lstm_overall['fde_m'])}
        },
        'constant': {
            'n_samples': int(len(const_target_idx)),
            'percentage': float(100*len(const_target_idx)/len(y_test)),
            'kinematic': {'ade_m': float(kinematic_const['ade_m']), 'fde_m': float(kinematic_const['fde_m'])},
            'lstm': {'ade_m': float(lstm_const['ade_m']), 'fde_m': float(lstm_const['fde_m'])}
        },
        'maneuvering': {
            'n_samples': int(len(maneuv_target_idx)),
            'percentage': float(100*len(maneuv_target_idx)/len(y_test)),
            'kinematic': {'ade_m': float(kinematic_maneuv['ade_m']), 'fde_m': float(kinematic_maneuv['fde_m'])},
            'lstm': {'ade_m': float(lstm_maneuv['ade_m']), 'fde_m': float(lstm_maneuv['fde_m'])}
        }
    }
    
    with open('logs/stratified_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*80)
    print(f"Results saved to: logs/stratified_results.json")
    print("="*80)


if __name__ == "__main__":
    main()
