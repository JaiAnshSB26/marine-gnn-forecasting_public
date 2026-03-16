"""
Debug LSTM predictions to understand what's going wrong.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import json

# Load test data
X_test = np.load('data/processed/X_test_multistep_h6.npy')
y_test = np.load('data/processed/y_test_multistep_h6.npy')

# Load metadata
with open('data/processed/metadata_multistep_h6.json') as f:
    metadata = json.load(f)

norm_stats = metadata['norm_stats']

print("="*80)
print("DEBUGGING LSTM PREDICTIONS")
print("="*80)

print(f"\nData shapes:")
print(f"  X_test: {X_test.shape}")
print(f"  y_test: {y_test.shape}")

print(f"\nNormalization stats:")
for key, (mean, std) in norm_stats.items():
    print(f"  {key:8s}: mean={mean:8.4f}, std={std:8.4f}")

# Load LSTM model
from src.models.lstm_seq2seq import LSTMSeq2Seq

checkpoint = torch.load('checkpoints/seq2seq_h6_best.pt', map_location='cpu')

model = LSTMSeq2Seq(
    input_size=7,
    hidden_size=128,
    output_size=5,
    num_layers=3,
    horizon=6,
    dropout=0.2
)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Get predictions for first 5 samples
print("\n" + "="*80)
print("SAMPLE PREDICTIONS (first 5 test samples)")
print("="*80)

with torch.no_grad():
    X_tensor = torch.FloatTensor(X_test[:5])
    preds = model(X_tensor).cpu().numpy()

from src.utils_geo import haversine_distance

for i in range(5):
    print(f"\n--- Sample {i+1} ---")
    
    # Last input state (normalized)
    last_input = X_test[i, -1, :]
    print(f"Last input (normalized): lon={last_input[0]:.4f}, lat={last_input[1]:.4f}, speed={last_input[6]:.4f}")
    
    # Denormalize last input
    last_lon = last_input[0] * norm_stats['lon'][1] + norm_stats['lon'][0]
    last_lat = last_input[1] * norm_stats['lat'][1] + norm_stats['lat'][0]
    last_speed = last_input[6] * norm_stats['speed'][1] + norm_stats['speed'][0]
    print(f"Last input (real): lon={last_lon:.4f}, lat={last_lat:.4f}, speed={last_speed:.2f} knots")
    
    print(f"\nStep 1 prediction:")
    # Normalized prediction
    pred_step1 = preds[i, 0, :]
    print(f"  Normalized: lon={pred_step1[0]:.4f}, lat={pred_step1[1]:.4f}, speed={pred_step1[2]:.4f}")
    
    # Denormalize prediction
    pred_lon = pred_step1[0] * norm_stats['lon'][1] + norm_stats['lon'][0]
    pred_lat = pred_step1[1] * norm_stats['lat'][1] + norm_stats['lat'][0]
    pred_speed = pred_step1[2] * norm_stats['speed'][1] + norm_stats['speed'][0]
    print(f"  Real: lon={pred_lon:.4f}, lat={pred_lat:.4f}, speed={pred_speed:.2f} knots")
    
    # Ground truth
    true_step1 = y_test[i, 0, :]
    print(f"  True (normalized): lon={true_step1[0]:.4f}, lat={true_step1[1]:.4f}, speed={true_step1[2]:.4f}")
    
    true_lon = true_step1[0] * norm_stats['lon'][1] + norm_stats['lon'][0]
    true_lat = true_step1[1] * norm_stats['lat'][1] + norm_stats['lat'][0]
    true_speed = true_step1[2] * norm_stats['speed'][1] + norm_stats['speed'][0]
    print(f"  True (real): lon={true_lon:.4f}, lat={true_lat:.4f}, speed={true_speed:.2f} knots")
    
    # Error (haversine signature: lon1, lat1, lon2, lat2)
    error_m = haversine_distance(pred_lon, pred_lat, true_lon, true_lat)
    print(f"  Error: {error_m:.1f} meters")
    
    # Check if prediction is reasonable
    movement_from_last = haversine_distance(last_lon, last_lat, pred_lon, pred_lat)
    print(f"  Movement from last position: {movement_from_last:.1f} meters")

print("\n" + "="*80)
print("CHECKING PREDICTION STATISTICS")
print("="*80)

# Get all predictions
with torch.no_grad():
    X_tensor = torch.FloatTensor(X_test)
    all_preds = model(X_tensor).cpu().numpy()

print(f"\nPrediction array shape: {all_preds.shape}")
print(f"Prediction stats (normalized):")
print(f"  lon:   min={all_preds[:,:,0].min():.4f}, max={all_preds[:,:,0].max():.4f}, mean={all_preds[:,:,0].mean():.4f}")
print(f"  lat:   min={all_preds[:,:,1].min():.4f}, max={all_preds[:,:,1].max():.4f}, mean={all_preds[:,:,1].mean():.4f}")
print(f"  speed: min={all_preds[:,:,2].min():.4f}, max={all_preds[:,:,2].max():.4f}, mean={all_preds[:,:,2].mean():.4f}")

print(f"\nGround truth stats (normalized):")
print(f"  lon:   min={y_test[:,:,0].min():.4f}, max={y_test[:,:,0].max():.4f}, mean={y_test[:,:,0].mean():.4f}")
print(f"  lat:   min={y_test[:,:,1].min():.4f}, max={y_test[:,:,1].max():.4f}, mean={y_test[:,:,1].mean():.4f}")
print(f"  speed: min={y_test[:,:,2].min():.4f}, max={y_test[:,:,2].max():.4f}, mean={y_test[:,:,2].mean():.4f}")

# Check if predictions are just constant
print(f"\nPrediction variance (is model just outputting constants?):")
print(f"  lon variance:   {all_preds[:,:,0].var():.6f}")
print(f"  lat variance:   {all_preds[:,:,1].var():.6f}")
print(f"  speed variance: {all_preds[:,:,2].var():.6f}")

print("\n" + "="*80)
