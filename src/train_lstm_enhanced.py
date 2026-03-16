"""
Train LSTM Seq2Seq with ENHANCED FEATURES (13 features).
Run with: python src/train_lstm_enhanced.py
"""

import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_seq2seq import LSTMSeq2Seq
from src.metrics import evaluate_multistep_predictions, print_multistep_metrics


def load_enhanced_data(split: str):
    """Load enhanced multistep data (13 features)."""
    X = np.load(f'data/processed/X_{split}_enhanced_seq10_h6.npy')
    y = np.load(f'data/processed/y_{split}_enhanced_seq10_h6.npy')
    return X, y


def create_dataloader(X, y, batch_size, shuffle=True):
    """Create PyTorch DataLoader."""
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_epoch(model, dataloader, optimizer, criterion, device, tf_ratio=0.5):
    """Train one epoch with teacher forcing."""
    model.train()
    total_loss = 0.0
    
    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        predictions = model(X_batch, y=y_batch, teacher_forcing_ratio=tf_ratio)
        loss = criterion(predictions, y_batch)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item() * X_batch.size(0)
    
    return total_loss / len(dataloader.dataset)


def evaluate_epoch(model, dataloader, criterion, device):
    """Evaluate on validation/test set (autoregressive mode)."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Autoregressive prediction (no teacher forcing)
            predictions = model(X_batch, teacher_forcing_ratio=0.0)
            loss = criterion(predictions, y_batch)
            
            total_loss += loss.item() * X_batch.size(0)
            all_preds.append(predictions.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    return avg_loss, all_preds, all_targets


def main():
    print("="*80)
    print("Training LSTM Seq2Seq with ENHANCED FEATURES (13 features)")
    print("="*80)
    
    # Hyperparameters (optimized based on supervisor recommendation)
    SEQ_LEN = 10
    HORIZON = 6
    EPOCHS = 20  # Reduced from 30 to avoid overfitting
    BATCH_SIZE = 64
    LR = 1e-3
    HIDDEN_SIZE = 128
    NUM_LAYERS = 3
    DROPOUT = 0.2
    PATIENCE = 7  # Increased patience for early stopping
    TF_START = 0.5
    TF_DECAY = 0.05
    
    # Load metadata for normalization stats
    with open('data/processed/metadata_enhanced_seq10_h6.json') as f:
        metadata = json.load(f)
    norm_stats = metadata['norm_stats']
    
    print(f"\nHyperparameters:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Hidden size: {HIDDEN_SIZE}")
    print(f"  Layers: {NUM_LAYERS}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LR}")
    print(f"  Early stopping patience: {PATIENCE}")
    
    # Load data
    print("\nLoading enhanced data (13 features)...")
    X_train, y_train = load_enhanced_data('train')
    X_val, y_val = load_enhanced_data('val')
    X_test, y_test = load_enhanced_data('test')
    
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")
    print(f"Features: {X_train.shape[-1]}")
    
    # Create dataloaders
    train_loader = create_dataloader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, BATCH_SIZE, shuffle=False)
    test_loader = create_dataloader(X_test, y_test, BATCH_SIZE, shuffle=False)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create model
    input_size = X_train.shape[2]  # 13 features
    output_size = y_train.shape[2]  # 5 outputs
    
    model = LSTMSeq2Seq(
        input_size=input_size,
        hidden_size=HIDDEN_SIZE,
        output_size=output_size,
        num_layers=NUM_LAYERS,
        horizon=HORIZON,
        dropout=DROPOUT
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: LSTM Seq2Seq")
    print(f"  Input: {input_size} features")
    print(f"  Output: {output_size} targets")
    print(f"  Parameters: {n_params:,}")
    
    # Optimizer and loss
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    
    # Training loop
    print(f"\n{'='*80}")
    print(f"Training for {EPOCHS} epochs...")
    print(f"{'='*80}")
    
    best_val_loss = float('inf')
    patience_counter = 0
    tf_ratio = TF_START
    history = {'train_loss': [], 'val_loss': [], 'teacher_forcing': []}
    
    start_time = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, tf_ratio)
        val_loss, _, _ = evaluate_epoch(model, val_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['teacher_forcing'].append(tf_ratio)
        
        print(f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | TF: {tf_ratio:.2f}")
        
        # Decay teacher forcing
        tf_ratio = max(0.0, tf_ratio - TF_DECAY)
        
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
                'hyperparameters': {
                    'hidden_size': HIDDEN_SIZE,
                    'num_layers': NUM_LAYERS,
                    'dropout': DROPOUT,
                    'input_size': input_size,
                    'output_size': output_size,
                    'horizon': HORIZON
                }
            }, 'checkpoints/lstm_enhanced_h6_best.pt')
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}")
                break
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.1f}s")
    
    # Load best model for evaluation
    checkpoint = torch.load('checkpoints/lstm_enhanced_h6_best.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model from epoch {checkpoint['epoch']}")
    
    # Evaluate on test set
    print("\n" + "="*80)
    print("Evaluating on test set (autoregressive mode)...")
    print("="*80)
    
    test_loss, test_preds, test_targets = evaluate_epoch(model, test_loader, criterion, device)
    
    # Compute metrics
    metrics = evaluate_multistep_predictions(
        test_preds, test_targets,
        norm_stats['lon'][0], norm_stats['lon'][1],
        norm_stats['lat'][0], norm_stats['lat'][1],
        norm_stats['speed'][0], norm_stats['speed'][1]
    )
    
    print_multistep_metrics(metrics, model_name="LSTM Seq2Seq (Enhanced)")
    
    # Save results
    results = {
        'model': 'lstm_seq2seq_enhanced',
        'features': 13,
        'args': {
            'seq_len': SEQ_LEN,
            'horizon': HORIZON,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'lr': LR,
            'hidden_size': HIDDEN_SIZE,
            'num_layers': NUM_LAYERS,
            'dropout': DROPOUT,
            'patience': PATIENCE,
            'teacher_forcing': TF_START,
            'tf_decay': TF_DECAY
        },
        'training_time_s': training_time,
        'best_epoch': checkpoint['epoch'],
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'metrics': metrics,
        'history': history
    }
    
    with open('logs/lstm_enhanced_h6_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to logs/lstm_enhanced_h6_results.json")
    print(f"Model saved to checkpoints/lstm_enhanced_h6_best.pt")


if __name__ == "__main__":
    main()
