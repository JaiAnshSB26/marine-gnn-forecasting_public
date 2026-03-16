"""
Train LSTM Seq2Seq model for multi-step maritime trajectory prediction.
Run with: python src/train_seq2seq.py --seq-len 10 --horizon 6 --epochs 20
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

from src.models.lstm_seq2seq import create_seq2seq_model
from src.metrics import evaluate_multistep_predictions, print_multistep_metrics


def load_multistep_data(processed_dir: str, split: str, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    """Load preprocessed multi-step data for a split."""
    suffix = f"_multistep_h{horizon}"
    X = np.load(os.path.join(processed_dir, f'X_{split}{suffix}.npy'))
    y = np.load(os.path.join(processed_dir, f'y_{split}{suffix}.npy'))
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
    device: torch.device,
    teacher_forcing_ratio: float = 0.5
) -> float:
    """Train for one epoch with teacher forcing."""
    model.train()
    total_loss = 0.0
    
    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with teacher forcing
        predictions = model(X_batch, y=y_batch, teacher_forcing_ratio=teacher_forcing_ratio)
        
        loss = criterion(predictions, y_batch)
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item() * X_batch.size(0)
    
    return total_loss / len(dataloader.dataset)


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate on a dataset (autoregressive mode)."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Inference mode (autoregressive, no teacher forcing)
            predictions = model(X_batch, y=None, teacher_forcing_ratio=0.0)
            loss = criterion(predictions, y_batch)
            
            total_loss += loss.item() * X_batch.size(0)
            all_preds.append(predictions.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    return avg_loss, all_preds, all_targets


def main():
    parser = argparse.ArgumentParser(description="Train LSTM Seq2Seq for multi-step prediction")
    parser.add_argument('--seq-len', type=int, default=10, help='Input sequence length')
    parser.add_argument('--horizon', type=int, default=6, help='Prediction horizon (H future steps)')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--hidden-size', type=int, default=64, help='LSTM hidden size')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--teacher-forcing', type=float, default=0.5, 
                        help='Teacher forcing ratio (0.0=autoregressive, 1.0=full TF)')
    parser.add_argument('--tf-decay', type=float, default=0.05,
                        help='Teacher forcing decay per epoch')
    args = parser.parse_args()
    
    # Paths
    processed_dir = os.path.join("data", "processed")
    checkpoint_dir = "checkpoints"
    logs_dir = "logs"
    os.makedirs(checkpoint_dir, exist_ok=True)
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
    print(f"Loaded metadata. Seq len: {metadata['seq_len']}, Horizon: {metadata['horizon']}")
    
    # Verify parameters match
    if args.seq_len != metadata['seq_len']:
        print(f"Warning: --seq-len {args.seq_len} != data seq_len {metadata['seq_len']}")
    if args.horizon != metadata['horizon']:
        print(f"Warning: --horizon {args.horizon} != data horizon {metadata['horizon']}")
    
    # Load data
    print("\nLoading multi-step data...")
    X_train, y_train = load_multistep_data(processed_dir, 'train', args.horizon)
    X_val, y_val = load_multistep_data(processed_dir, 'val', args.horizon)
    X_test, y_test = load_multistep_data(processed_dir, 'test', args.horizon)
    
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")
    
    # Create dataloaders
    train_loader = create_dataloader(X_train, y_train, args.batch_size, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, args.batch_size, shuffle=False)
    test_loader = create_dataloader(X_test, y_test, args.batch_size, shuffle=False)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create model
    input_size = X_train.shape[2]  # number of features
    output_size = y_train.shape[2]  # number of targets per timestep
    
    model = create_seq2seq_model(
        input_size=input_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        output_size=output_size,
        dropout=args.dropout,
        horizon=args.horizon
    )
    model = model.to(device)
    
    print(f"\nModel architecture (Seq2Seq):")
    print(f"  Input size: {input_size}")
    print(f"  Hidden size: {args.hidden_size}")
    print(f"  Num layers: {args.num_layers}")
    print(f"  Output size: {output_size}")
    print(f"  Horizon: {args.horizon}")
    print(f"  Parameters: {model.count_parameters():,}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"Initial teacher forcing ratio: {args.teacher_forcing}")
    
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'teacher_forcing': []}
    
    start_time = time.time()
    tf_ratio = args.teacher_forcing
    
    for epoch in range(1, args.epochs + 1):
        # Train with current teacher forcing ratio
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            teacher_forcing_ratio=tf_ratio
        )
        
        # Validate (always autoregressive)
        val_loss, val_preds, val_targets = evaluate_epoch(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['teacher_forcing'].append(tf_ratio)
        
        print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | TF: {tf_ratio:.2f}")
        
        # Decay teacher forcing
        tf_ratio = max(0.0, tf_ratio - args.tf_decay)
        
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
            }, os.path.join(checkpoint_dir, f'seq2seq_h{args.horizon}_best.pt'))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.1f}s")
    
    # Load best model for evaluation
    checkpoint = torch.load(os.path.join(checkpoint_dir, f'seq2seq_h{args.horizon}_best.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    # Evaluate on test set
    print("\nEvaluating on test set (autoregressive mode)...")
    test_loss, test_preds, test_targets = evaluate_epoch(model, test_loader, criterion, device)
    
    # Compute multi-step metrics
    metrics = evaluate_multistep_predictions(
        test_preds, test_targets,
        lon_mean=norm_stats['lon'][0], lon_std=norm_stats['lon'][1],
        lat_mean=norm_stats['lat'][0], lat_std=norm_stats['lat'][1],
        speed_mean=norm_stats['speed'][0], speed_std=norm_stats['speed'][1]
    )
    
    print_multistep_metrics(metrics, "LSTM Seq2Seq")
    
    # Save results
    results = {
        'model': 'lstm_seq2seq',
        'args': vars(args),
        'training_time_s': training_time,
        'best_epoch': checkpoint['epoch'],
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'metrics': metrics,
        'history': history
    }
    
    results_path = os.path.join(logs_dir, f'seq2seq_h{args.horizon}_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
