"""
Quick training script for enhanced features.

Run with: python src/train_enhanced.py
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.lstm_seq2seq import LSTMSeq2Seq
from src.metrics import evaluate_multistep_predictions, print_multistep_metrics

# Load enhanced data
print("Loading enhanced data...")
X_train = np.load('data/processed/X_train_enhanced_seq10_h6.npy')
y_train = np.load('data/processed/y_train_enhanced_seq10_h6.npy')
X_val = np.load('data/processed/X_val_enhanced_seq10_h6.npy')
y_val = np.load('data/processed/y_val_enhanced_seq10_h6.npy')
X_test = np.load('data/processed/X_test_enhanced_seq10_h6.npy')
y_test = np.load('data/processed/y_test_enhanced_seq10_h6.npy')

print(f"Train: X={X_train.shape}, y={y_train.shape}")
print(f"Val:   X={X_val.shape}, y={y_val.shape}")
print(f"Test:  X={X_test.shape}, y={y_test.shape}")
print(f"Features: {X_train.shape[2]} (was 7, now 13 with enhancements)")

# Create dataloaders
batch_size = 64
train_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train)),
    batch_size=batch_size, shuffle=True
)
val_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val)),
    batch_size=batch_size, shuffle=False
)
test_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test)),
    batch_size=batch_size, shuffle=False
)

# Create model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTMSeq2Seq(
    input_size=13,  # Enhanced features
    hidden_size=128,
    output_size=5,
    num_layers=3,
    horizon=6,
    dropout=0.2
).to(device)

print(f"\nModel: {sum(p.numel() for p in model.parameters()):,} parameters")
print(f"Device: {device}")

# Training setup
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)

# Training loop
epochs = 30
best_val_loss = float('inf')
patience_counter = 0
max_patience = 10

print("\nTraining...")
for epoch in range(epochs):
    # Train
    model.train()
    train_loss = 0.0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        pred = model(X_batch, y=y_batch, teacher_forcing_ratio=max(0.5-epoch*0.02, 0))
        loss = criterion(pred, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item() * len(X_batch)
    train_loss /= len(train_loader.dataset)
    
    # Validate
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            val_loss += loss.item() * len(X_batch)
    val_loss /= len(val_loader.dataset)
    
    scheduler.step(val_loss)
    
    # Save best
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'logs/lstm_enhanced.pt')
        marker = " ✓"
    else:
        patience_counter += 1
        marker = ""
    
    print(f"Epoch {epoch+1:2d}/{epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}{marker}")
    
    if patience_counter >= max_patience:
        print(f"Early stopping at epoch {epoch+1}")
        break

# Load best and evaluate
model.load_state_dict(torch.load('logs/lstm_enhanced.pt'))
model.eval()

with torch.no_grad():
    X_test_t = torch.FloatTensor(X_test).to(device)
    predictions = model(X_test_t).cpu().numpy()

# Load metadata for denormalization
with open('data/processed/metadata_enhanced_seq10_h6.json') as f:
    metadata = json.load(f)

# Extract normalization stats
norm_stats = metadata['norm_stats']
lon_mean, lon_std = norm_stats['lon']
lat_mean, lat_std = norm_stats['lat']
speed_mean, speed_std = norm_stats['speed']

# Evaluate
metrics = evaluate_multistep_predictions(
    predictions, y_test, 
    lon_mean, lon_std, lat_mean, lat_std, speed_mean, speed_std
)

print("\n" + "="*70)
print("ENHANCED MODEL RESULTS")
print("="*70)
print_multistep_metrics(metrics)

# Save results
results = {
    'model': 'lstm_seq2seq_enhanced',
    'features': 13,
    'metrics': {
        'ade_m': float(metrics['ade_m']),
        'fde_m': float(metrics['fde_m']),
        'speed_mae': float(metrics['speed_mae']),
        'course_mae_deg': float(metrics['course_mae'])
    },
    'best_val_loss': float(best_val_loss)
}

with open('logs/seq2seq_enhanced_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "="*70)
print("Compare with baseline (7 features):")
print("Run: python src/compare_models.py")
