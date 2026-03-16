"""
Kinematic (Constant Velocity) Baseline for maritime trajectory prediction.

This baseline assumes constant velocity:
- Extrapolates position using velocity estimated from last two points
- Keeps speed and course constant from the last observed value

Supports both single-step and multi-step prediction.
"""

import numpy as np
from typing import Dict, Tuple
import json
import os


class KinematicBaseline:
    """
    Constant-velocity baseline predictor.
    
    For position: estimates velocity from last two points and extrapolates.
    For speed/course: uses the last observed value (persistence).
    """
    
    def __init__(self, norm_stats: Dict[str, Tuple[float, float]]):
        """
        Initialize with normalization statistics.
        
        Args:
            norm_stats: Dictionary with (mean, std) for lon, lat, speed
        """
        self.norm_stats = norm_stats
    
    def predict(self, X: np.ndarray, timestamps: np.ndarray = None) -> np.ndarray:
        """
        Make single-step predictions using kinematic model.
        
        Args:
            X: Input sequences of shape (N, seq_len, n_features)
               Features: [lon, lat, speed, sin_course, cos_course, sin_heading, cos_heading]
               (normalized lon/lat/speed)
            timestamps: Optional array of target timestamps (not used in this simple version)
        
        Returns:
            Predictions of shape (N, 5) for [lon, lat, speed, sin_course, cos_course]
        """
        N, seq_len, n_features = X.shape
        predictions = np.zeros((N, 5))
        
        for i in range(N):
            seq = X[i]  # (seq_len, n_features)
            
            # Get last two positions (still normalized)
            lon_t1 = seq[-2, 0]  # second to last
            lat_t1 = seq[-2, 1]
            lon_t = seq[-1, 0]   # last
            lat_t = seq[-1, 1]
            
            # Velocity in normalized space (simple approximation)
            # This assumes uniform time steps, which may not be true
            # A more sophisticated version would use actual timestamps
            d_lon = lon_t - lon_t1
            d_lat = lat_t - lat_t1
            
            # Extrapolate to next step
            pred_lon = lon_t + d_lon
            pred_lat = lat_t + d_lat
            
            # Speed and course: use last value (persistence)
            pred_speed = seq[-1, 2]
            pred_sin_course = seq[-1, 3]
            pred_cos_course = seq[-1, 4]
            
            predictions[i] = [pred_lon, pred_lat, pred_speed, pred_sin_course, pred_cos_course]
        
        return predictions
    
    def predict_multistep(self, X: np.ndarray, horizon: int) -> np.ndarray:
        """
        Make multi-step predictions using constant velocity extrapolation.
        
        For each step h in [1, horizon]:
        - Position: extrapolate using constant velocity for h steps
        - Speed/course: persistence (same as last observed)
        
        Args:
            X: Input sequences of shape (N, seq_len, n_features)
            horizon: Number of future steps to predict
        
        Returns:
            Predictions of shape (N, horizon, 5)
        """
        N, seq_len, n_features = X.shape
        predictions = np.zeros((N, horizon, 5))
        
        for i in range(N):
            seq = X[i]  # (seq_len, n_features)
            
            # Get last two positions for velocity estimation
            lon_t1 = seq[-2, 0]
            lat_t1 = seq[-2, 1]
            lon_t = seq[-1, 0]
            lat_t = seq[-1, 1]
            
            # Velocity per step (in normalized space)
            d_lon = lon_t - lon_t1
            d_lat = lat_t - lat_t1
            
            # Speed and course: persistence from last observation
            speed = seq[-1, 2]
            sin_course = seq[-1, 3]
            cos_course = seq[-1, 4]
            
            # Extrapolate for each horizon step
            for h in range(horizon):
                pred_lon = lon_t + (h + 1) * d_lon
                pred_lat = lat_t + (h + 1) * d_lat
                predictions[i, h] = [pred_lon, pred_lat, speed, sin_course, cos_course]
        
        return predictions
    
    def predict_denormalized(
        self,
        X: np.ndarray,
        timestamps: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions and return both normalized and denormalized values.
        
        Returns:
            Tuple of (normalized_predictions, denormalized_predictions)
        """
        pred_norm = self.predict(X, timestamps)
        
        # Denormalize
        pred_denorm = pred_norm.copy()
        pred_denorm[:, 0] = pred_norm[:, 0] * self.norm_stats['lon'][1] + self.norm_stats['lon'][0]
        pred_denorm[:, 1] = pred_norm[:, 1] * self.norm_stats['lat'][1] + self.norm_stats['lat'][0]
        pred_denorm[:, 2] = pred_norm[:, 2] * self.norm_stats['speed'][1] + self.norm_stats['speed'][0]
        # sin/cos stay the same
        
        return pred_norm, pred_denorm


def load_kinematic_baseline(metadata_path: str) -> KinematicBaseline:
    """
    Load kinematic baseline with normalization stats from metadata.
    
    Args:
        metadata_path: Path to metadata.json
    
    Returns:
        KinematicBaseline instance
    """
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    norm_stats = {k: tuple(v) for k, v in metadata['norm_stats'].items()}
    return KinematicBaseline(norm_stats)


if __name__ == "__main__":
    # Quick test
    print("Testing Kinematic Baseline...")
    
    # Mock normalization stats
    norm_stats = {
        'lon': (24.0, 1.0),
        'lat': (38.0, 0.5),
        'speed': (8.0, 2.0)
    }
    
    model = KinematicBaseline(norm_stats)
    
    # Create dummy input
    N = 10
    seq_len = 5
    n_features = 7
    X = np.random.randn(N, seq_len, n_features)
    
    # Predict
    pred = model.predict(X)
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {pred.shape}")
    print("Test passed!")
