"""
Training Script for CNN Baselines

Trains CNN models for trajectory prediction as an alternative to LSTM.
Per supervisor: "CNN as 3rd baseline - simple, neural network window."

Run with:
    python src/train_cnn.py --seq-len 10 --horizon 6 --epochs 20
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.cnn_baseline import CNNSeq2Seq, DilatedCNNSeq2Seq


def load_data(seq_len: int, horizon: int) -> Tuple[np.ndarray, ...]:
    """Load preprocessed multi-step windows."""
    base = os.path.join("data", "processed")
    
    train_data = np.load(os.path.join(base, f"windows_seq{seq_len}_h{horizon}_train.npz"))
    val_data = np.load(os.path.join(base, f"windows_seq{seq_len}_h{horizon}_val.npz"))
    
    return (
        train_data['X'], train_data['Y'],
        val_data['X'], val_data['Y']
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for X_batch, Y_batch in loader:
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)
        
        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = criterion(predictions, Y_batch)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    
    return total_loss / len(loader.dataset)


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str
) -> float:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for X_batch, Y_batch in loader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)
            
            predictions = model(X_batch)
            loss = criterion(predictions, Y_batch)
            total_loss += loss.item() * len(X_batch)
    
    return total_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train CNN baseline")
    parser.add_argument('--seq-len', type=int, default=10)
    parser.add_argument('--horizon', type=int, default=6)
    parser.add_argument('--hidden-channels', type=int, default=64)
    parser.add_argument('--num-layers', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--model-type', type=str, default='standard',
                        choices=['standard', 'dilated'],
                        help="CNN type: standard or dilated")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print("="*70)
    print("CNN BASELINE TRAINING")
    print("="*70)
    print(f"\nModel type: {args.model_type}")
    print(f"Sequence length: {args.seq_len}")
    print(f"Prediction horizon: {args.horizon}")
    print(f"Device: {args.device}")
    
    # Load data
    print("\nLoading data...")
    try:
        X_train, Y_train, X_val, Y_val = load_data(args.seq_len, args.horizon)
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print(f"Run: python -m src.data.make_windows_multistep --seq-len {args.seq_len} --horizon {args.horizon}")
        return
    
    print(f"Train: {len(X_train):,} samples")
    print(f"Val:   {len(X_val):,} samples")
    
    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(Y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(Y_val)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    n_features = X_train.shape[-1]
    
    if args.model_type == 'dilated':
        model = DilatedCNNSeq2Seq(
            input_size=n_features,
            seq_len=args.seq_len,
            output_size=n_features,
            horizon=args.horizon,
            hidden_channels=args.hidden_channels,
            num_layers=args.num_layers,
            dropout=0.2
        )
        model_name = f"cnn_dilated_seq{args.seq_len}_h{args.horizon}.pt"
    else:
        model = CNNSeq2Seq(
            input_size=n_features,
            seq_len=args.seq_len,
            output_size=n_features,
            horizon=args.horizon,
            hidden_channels=args.hidden_channels,
            num_layers=args.num_layers,
            dropout=0.2
        )
        model_name = f"cnn_seq2seq_seq{args.seq_len}_h{args.horizon}.pt"
    
    model = model.to(args.device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {args.model_type} CNN")
    print(f"Parameters: {n_params:,}")
    
    # Training setup
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    os.makedirs("logs", exist_ok=True)
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = 15
    
    print("\nTraining...")
    print("-"*50)
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, args.device)
        val_loss = validate(model, val_loader, criterion, args.device)
        
        scheduler.step(val_loss)
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join("logs", model_name))
            marker = " ✓ (saved)"
        else:
            patience_counter += 1
            marker = ""
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
              f"LR: {current_lr:.2e}{marker}")
        
        # Early stopping
        if patience_counter >= max_patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    print("-"*50)
    print(f"\nBest validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: logs/{model_name}")
    
    # Summary comparison
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print(f"""
1. Evaluate CNN baseline:
   python src/eval_multistep.py --seq-len {args.seq_len} --horizon {args.horizon} --model cnn

2. Compare with LSTM:
   - Run stratified evaluation to see where each model excels
   python src/analysis/stratified_evaluation.py --seq-len {args.seq_len} --horizon {args.horizon}

3. Try dilated CNN for longer histories:
   python src/train_cnn.py --model-type dilated --seq-len {args.seq_len} --horizon {args.horizon}
""")


if __name__ == "__main__":
    main()
