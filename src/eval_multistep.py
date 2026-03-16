"""
Evaluate multi-step baseline models on the test set.
Run with: python src/eval_multistep.py --seq-len 10 --horizon 6

This script evaluates:
1. Kinematic (constant velocity) baseline for H steps
2. LSTM Seq2Seq baseline (if checkpoint exists)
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

from src.models.kinematic_baseline import KinematicBaseline
from src.models.lstm_seq2seq import create_seq2seq_model
from src.metrics import evaluate_multistep_predictions, print_multistep_metrics


def load_multistep_data(processed_dir: str, split: str, horizon: int):
    """Load preprocessed multi-step data for a split."""
    suffix = f"_multistep_h{horizon}"
    X = np.load(os.path.join(processed_dir, f'X_{split}{suffix}.npy'))
    y = np.load(os.path.join(processed_dir, f'y_{split}{suffix}.npy'))
    return X, y


def evaluate_kinematic_multistep(
    X: np.ndarray,
    y: np.ndarray,
    norm_stats: dict,
    horizon: int
) -> dict:
    """Evaluate kinematic baseline for multi-step prediction."""
    # Convert norm_stats values to tuples if needed
    norm_stats_tuples = {k: tuple(v) if isinstance(v, list) else v for k, v in norm_stats.items()}
    model = KinematicBaseline(norm_stats_tuples)
    predictions = model.predict_multistep(X, horizon)
    
    metrics = evaluate_multistep_predictions(
        predictions, y,
        lon_mean=norm_stats['lon'][0], lon_std=norm_stats['lon'][1],
        lat_mean=norm_stats['lat'][0], lat_std=norm_stats['lat'][1],
        speed_mean=norm_stats['speed'][0], speed_std=norm_stats['speed'][1]
    )
    
    return metrics


def evaluate_seq2seq(
    X: np.ndarray,
    y: np.ndarray,
    norm_stats: dict,
    checkpoint_path: str,
    horizon: int
) -> dict:
    """Evaluate LSTM Seq2Seq baseline."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint['args']
    
    # Create model
    input_size = X.shape[2]
    output_size = y.shape[2]
    
    model = create_seq2seq_model(
        input_size=input_size,
        hidden_size=args['hidden_size'],
        num_layers=args['num_layers'],
        output_size=output_size,
        dropout=args['dropout'],
        horizon=horizon
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Predict in batches
    X_tensor = torch.FloatTensor(X).to(device)
    batch_size = 256
    predictions = []
    
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            # Autoregressive prediction (no teacher forcing)
            pred = model(batch, y=None, teacher_forcing_ratio=0.0)
            predictions.append(pred.cpu().numpy())
    
    predictions = np.concatenate(predictions, axis=0)
    
    metrics = evaluate_multistep_predictions(
        predictions, y,
        lon_mean=norm_stats['lon'][0], lon_std=norm_stats['lon'][1],
        lat_mean=norm_stats['lat'][0], lat_std=norm_stats['lat'][1],
        speed_mean=norm_stats['speed'][0], speed_std=norm_stats['speed'][1]
    )
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-step baselines")
    parser.add_argument('--seq-len', type=int, default=10, help='Input sequence length')
    parser.add_argument('--horizon', type=int, default=6, help='Prediction horizon')
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test'],
                        help='Which split to evaluate on')
    args = parser.parse_args()
    
    # Paths
    processed_dir = os.path.join("data", "processed")
    checkpoint_dir = "checkpoints"
    logs_dir = "logs"
    os.makedirs(logs_dir, exist_ok=True)
    
    # Load metadata
    metadata_path = os.path.join(processed_dir, f'metadata_multistep_h{args.horizon}.json')
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found.")
        print(f"Run: python -m src.data.make_windows_multistep --seq-len {args.seq_len} --horizon {args.horizon}")
        return
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    norm_stats = metadata['norm_stats']
    print(f"Loaded metadata. Horizon: {metadata['horizon']}")
    
    # Load data
    print(f"\nLoading {args.split} data (horizon={args.horizon})...")
    X, y = load_multistep_data(processed_dir, args.split, args.horizon)
    print(f"Loaded X={X.shape}, y={y.shape}")
    
    results = []
    
    # Evaluate Kinematic baseline
    print("\n" + "="*60)
    print("Evaluating Kinematic (Constant Velocity) Baseline")
    print("="*60)
    
    kinematic_metrics = evaluate_kinematic_multistep(X, y, norm_stats, args.horizon)
    print_multistep_metrics(kinematic_metrics, "Kinematic Baseline")
    
    kinematic_row = {
        'model': 'Kinematic',
        'horizon': args.horizon,
        'ade_m': kinematic_metrics['ade_m'],
        'fde_m': kinematic_metrics['fde_m'],
        'speed_mae': kinematic_metrics['speed_mae'],
        'course_mae_deg': kinematic_metrics['course_mae_deg']
    }
    # Add per-step errors
    for t in range(args.horizon):
        kinematic_row[f'error_step_{t+1}_m'] = kinematic_metrics[f'error_step_{t+1}_m']
    results.append(kinematic_row)
    
    # Evaluate Seq2Seq if checkpoint exists
    seq2seq_checkpoint = os.path.join(checkpoint_dir, f'seq2seq_h{args.horizon}_best.pt')
    if os.path.exists(seq2seq_checkpoint):
        print("\n" + "="*60)
        print("Evaluating LSTM Seq2Seq Baseline")
        print("="*60)
        
        seq2seq_metrics = evaluate_seq2seq(X, y, norm_stats, seq2seq_checkpoint, args.horizon)
        print_multistep_metrics(seq2seq_metrics, "LSTM Seq2Seq")
        
        seq2seq_row = {
            'model': 'LSTM_Seq2Seq',
            'horizon': args.horizon,
            'ade_m': seq2seq_metrics['ade_m'],
            'fde_m': seq2seq_metrics['fde_m'],
            'speed_mae': seq2seq_metrics['speed_mae'],
            'course_mae_deg': seq2seq_metrics['course_mae_deg']
        }
        for t in range(args.horizon):
            seq2seq_row[f'error_step_{t+1}_m'] = seq2seq_metrics[f'error_step_{t+1}_m']
        results.append(seq2seq_row)
    else:
        print(f"\nSeq2Seq checkpoint not found at {seq2seq_checkpoint}")
        print(f"Run: python src/train_seq2seq.py --seq-len {args.seq_len} --horizon {args.horizon} --epochs 20")
    
    # Save comparison results
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*60)
    print("MULTI-STEP COMPARISON SUMMARY")
    print("="*60)
    print(f"Horizon: {args.horizon} steps\n")
    
    # Print summary table
    summary_cols = ['model', 'ade_m', 'fde_m', 'speed_mae', 'course_mae_deg']
    print(results_df[summary_cols].to_string(index=False))
    
    print("\nPer-step position errors (meters):")
    step_cols = ['model'] + [f'error_step_{t+1}_m' for t in range(args.horizon)]
    print(results_df[step_cols].to_string(index=False))
    
    # Save to CSV
    results_path = os.path.join(logs_dir, f'multistep_comparison_h{args.horizon}.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")
    
    # Save detailed results as JSON
    detailed_results = {
        'split': args.split,
        'horizon': args.horizon,
        'n_samples': len(X),
        'seq_len': metadata['seq_len'],
        'kinematic': kinematic_metrics
    }
    
    if os.path.exists(seq2seq_checkpoint):
        detailed_results['seq2seq'] = seq2seq_metrics
    
    json_path = os.path.join(logs_dir, f'multistep_eval_h{args.horizon}.json')
    with open(json_path, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    print(f"Detailed results saved to {json_path}")


if __name__ == "__main__":
    main()
