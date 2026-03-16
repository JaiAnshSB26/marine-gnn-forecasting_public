"""
Evaluate baseline models on the test set.
Run with: python src/eval_baselines.py --seq-len 10

This script evaluates:
1. Kinematic (constant velocity) baseline
2. LSTM baseline (if checkpoint exists)
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.kinematic_baseline import KinematicBaseline
from src.models.lstm_baseline import create_lstm_model
from src.metrics import evaluate_predictions, print_metrics


def load_data(processed_dir: str, split: str):
    """Load preprocessed data for a split."""
    X = np.load(os.path.join(processed_dir, f'X_{split}.npy'))
    y = np.load(os.path.join(processed_dir, f'y_{split}.npy'))
    return X, y


def evaluate_kinematic(
    X: np.ndarray,
    y: np.ndarray,
    norm_stats: dict
) -> dict:
    """Evaluate kinematic baseline."""
    model = KinematicBaseline(norm_stats)
    predictions = model.predict(X)
    
    metrics = evaluate_predictions(
        predictions, y,
        lon_mean=norm_stats['lon'][0], lon_std=norm_stats['lon'][1],
        lat_mean=norm_stats['lat'][0], lat_std=norm_stats['lat'][1],
        speed_mean=norm_stats['speed'][0], speed_std=norm_stats['speed'][1]
    )
    
    return metrics


def evaluate_lstm(
    X: np.ndarray,
    y: np.ndarray,
    norm_stats: dict,
    checkpoint_path: str
) -> dict:
    """Evaluate LSTM baseline."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint['args']
    
    # Create model
    input_size = X.shape[2]
    output_size = y.shape[1]
    
    model = create_lstm_model(
        input_size=input_size,
        hidden_size=args['hidden_size'],
        num_layers=args['num_layers'],
        output_size=output_size,
        dropout=args['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Predict
    X_tensor = torch.FloatTensor(X).to(device)
    batch_size = 256
    predictions = []
    
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            pred = model(batch)
            predictions.append(pred.cpu().numpy())
    
    predictions = np.concatenate(predictions, axis=0)
    
    metrics = evaluate_predictions(
        predictions, y,
        lon_mean=norm_stats['lon'][0], lon_std=norm_stats['lon'][1],
        lat_mean=norm_stats['lat'][0], lat_std=norm_stats['lat'][1],
        speed_mean=norm_stats['speed'][0], speed_std=norm_stats['speed'][1]
    )
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate baselines")
    parser.add_argument('--seq-len', type=int, default=10, help='Sequence length (for reference)')
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test'],
                        help='Which split to evaluate on')
    args = parser.parse_args()
    
    # Paths
    processed_dir = os.path.join("data", "processed")
    checkpoint_dir = "checkpoints"
    logs_dir = "logs"
    os.makedirs(logs_dir, exist_ok=True)
    
    # Load metadata
    metadata_path = os.path.join(processed_dir, 'metadata.json')
    if not os.path.exists(metadata_path):
        print("Error: metadata.json not found. Run make_windows first.")
        return
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Convert norm_stats values to tuples
    norm_stats = {k: tuple(v) for k, v in metadata['norm_stats'].items()}
    
    # Load data
    print(f"\nLoading {args.split} data...")
    X, y = load_data(processed_dir, args.split)
    print(f"Loaded {X.shape[0]:,} samples")
    
    results = []
    
    # Evaluate Kinematic baseline
    print("\n" + "="*60)
    print("Evaluating Kinematic (Constant Velocity) Baseline")
    print("="*60)
    
    kinematic_metrics = evaluate_kinematic(X, y, norm_stats)
    print_metrics(kinematic_metrics, "Kinematic Baseline")
    
    results.append({
        'model': 'Kinematic',
        'position_error_m': kinematic_metrics['position_error_m_mean'],
        'position_error_m_std': kinematic_metrics['position_error_m_std'],
        'position_error_m_median': kinematic_metrics['position_error_m_median'],
        'position_error_m_p90': kinematic_metrics['position_error_m_p90'],
        'speed_mae': kinematic_metrics['speed_mae'],
        'course_error_deg': kinematic_metrics['course_error_deg_mean'],
        'course_error_deg_std': kinematic_metrics['course_error_deg_std']
    })
    
    # Evaluate LSTM if checkpoint exists
    lstm_checkpoint = os.path.join(checkpoint_dir, 'lstm_best.pt')
    if os.path.exists(lstm_checkpoint):
        print("\n" + "="*60)
        print("Evaluating LSTM Baseline")
        print("="*60)
        
        lstm_metrics = evaluate_lstm(X, y, norm_stats, lstm_checkpoint)
        print_metrics(lstm_metrics, "LSTM Baseline")
        
        results.append({
            'model': 'LSTM',
            'position_error_m': lstm_metrics['position_error_m_mean'],
            'position_error_m_std': lstm_metrics['position_error_m_std'],
            'position_error_m_median': lstm_metrics['position_error_m_median'],
            'position_error_m_p90': lstm_metrics['position_error_m_p90'],
            'speed_mae': lstm_metrics['speed_mae'],
            'course_error_deg': lstm_metrics['course_error_deg_mean'],
            'course_error_deg_std': lstm_metrics['course_error_deg_std']
        })
    else:
        print(f"\nLSTM checkpoint not found at {lstm_checkpoint}")
        print("Run train_lstm.py first to train the LSTM model.")
    
    # Save comparison results
    results_df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    print(results_df.to_string(index=False))
    
    # Save to CSV
    results_path = os.path.join(logs_dir, 'baseline_comparison.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")
    
    # Save detailed results as JSON
    detailed_results = {
        'split': args.split,
        'n_samples': len(X),
        'seq_len': metadata['seq_len'],
        'kinematic': kinematic_metrics
    }
    
    if os.path.exists(lstm_checkpoint):
        detailed_results['lstm'] = lstm_metrics
    
    json_path = os.path.join(logs_dir, 'eval_results.json')
    with open(json_path, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    print(f"Detailed results saved to {json_path}")


if __name__ == "__main__":
    main()
