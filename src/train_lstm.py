"""
Train LSTM baseline model for maritime trajectory prediction.
Run with: python src/train_lstm.py --seq-len 10 --epochs 20
"""

import os
import sys
import argparse
import json
import time
import numpy as np

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from typing import Dict, Tuple

from src.models.lstm_baseline import create_lstm_model
from src.metrics import evaluate_predictions, print_metrics


def load_data(processed_dir: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load preprocessed data for a split."""
    X = np.load(os.path.join(processed_dir, f'X_{split}.npy'))
    y = np.load(os.path.join(processed_dir, f'y_{split}.npy'))
    return X, y


def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True
) -> DataLoader:
    """Create a PyTorch DataLoader from numpy arrays."""
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * X_batch.size(0)
    
    return total_loss / len(dataloader.dataset)


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate on a dataset."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            
            total_loss += loss.item() * X_batch.size(0)
            all_preds.append(predictions.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    return avg_loss, all_preds, all_targets


def main():
    parser = argparse.ArgumentParser(description="Train LSTM baseline")
    parser.add_argument('--seq-len', type=int, default=10, help='Sequence length (must match make_windows)')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--hidden-size', type=int, default=64, help='LSTM hidden size')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    args = parser.parse_args()
    
    # Paths
    processed_dir = os.path.join("data", "processed")
    checkpoint_dir = "checkpoints"
    logs_dir = "logs"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    # Load metadata
    with open(os.path.join(processed_dir, 'metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    norm_stats = metadata['norm_stats']
    print(f"Loaded metadata. Seq len from data: {metadata['seq_len']}")
    
    # Check seq_len matches
    if args.seq_len != metadata['seq_len']:
        print(f"Warning: --seq-len {args.seq_len} does not match data seq_len {metadata['seq_len']}")
        print(f"Using data seq_len: {metadata['seq_len']}")
    
    # Load data
    print("\nLoading data...")
    X_train, y_train = load_data(processed_dir, 'train')
    X_val, y_val = load_data(processed_dir, 'val')
    X_test, y_test = load_data(processed_dir, 'test')
    
    print(f"Train: {X_train.shape[0]:,} samples")
    print(f"Val:   {X_val.shape[0]:,} samples")
    print(f"Test:  {X_test.shape[0]:,} samples")
    
    # Create dataloaders
    train_loader = create_dataloader(X_train, y_train, args.batch_size, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, args.batch_size, shuffle=False)
    test_loader = create_dataloader(X_test, y_test, args.batch_size, shuffle=False)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create model
    input_size = X_train.shape[2]  # number of features
    output_size = y_train.shape[1]  # number of targets
    
    model = create_lstm_model(
        input_size=input_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        output_size=output_size,
        dropout=args.dropout
    )
    model = model.to(device)
    
    print(f"\nModel architecture:")
    print(f"  Input size: {input_size}")
    print(f"  Hidden size: {args.hidden_size}")
    print(f"  Num layers: {args.num_layers}")
    print(f"  Output size: {output_size}")
    print(f"  Parameters: {model.count_parameters():,}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}
    
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss, val_preds, val_targets = evaluate_epoch(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'args': vars(args)
            }, os.path.join(checkpoint_dir, 'lstm_best.pt'))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.1f}s")
    
    # Load best model for evaluation
    checkpoint = torch.load(os.path.join(checkpoint_dir, 'lstm_best.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_preds, test_targets = evaluate_epoch(model, test_loader, criterion, device)
    
    # Compute metrics
    metrics = evaluate_predictions(
        test_preds, test_targets,
        lon_mean=norm_stats['lon'][0], lon_std=norm_stats['lon'][1],
        lat_mean=norm_stats['lat'][0], lat_std=norm_stats['lat'][1],
        speed_mean=norm_stats['speed'][0], speed_std=norm_stats['speed'][1]
    )
    
    print_metrics(metrics, "LSTM Baseline")
    
    # Save results
    results = {
        'model': 'lstm_baseline',
        'args': vars(args),
        'training_time_s': training_time,
        'best_epoch': checkpoint['epoch'],
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'metrics': metrics,
        'history': history
    }
    
    results_path = os.path.join(logs_dir, 'lstm_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    
    # Also save as CSV for easy comparison
    import pandas as pd
    metrics_df = pd.DataFrame([{
        'model': 'LSTM',
        'position_error_m': metrics['position_error_m_mean'],
        'speed_mae': metrics['speed_mae'],
        'course_error_deg': metrics['course_error_deg_mean']
    }])
    metrics_df.to_csv(os.path.join(logs_dir, 'lstm_metrics.csv'), index=False)


if __name__ == "__main__":
    main()
