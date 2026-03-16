"""
Metrics for maritime trajectory prediction evaluation.
"""

import numpy as np
from typing import Dict
from src.utils_geo import haversine_distance, angular_error_degrees


def compute_position_error_meters(
    pred_lon: np.ndarray,
    pred_lat: np.ndarray,
    true_lon: np.ndarray,
    true_lat: np.ndarray
) -> np.ndarray:
    """
    Compute position error in meters using haversine distance.
    
    Args:
        pred_lon, pred_lat: Predicted positions (degrees)
        true_lon, true_lat: True positions (degrees)
    
    Returns:
        Array of position errors in meters
    """
    return haversine_distance(pred_lon, pred_lat, true_lon, true_lat)


def compute_speed_mae(pred_speed: np.ndarray, true_speed: np.ndarray) -> float:
    """
    Compute Mean Absolute Error for speed predictions.
    
    Args:
        pred_speed: Predicted speeds
        true_speed: True speeds
    
    Returns:
        MAE value
    """
    return float(np.mean(np.abs(pred_speed - true_speed)))


def compute_course_angular_error(
    pred_sin: np.ndarray,
    pred_cos: np.ndarray,
    true_sin: np.ndarray,
    true_cos: np.ndarray
) -> np.ndarray:
    """
    Compute angular error for course predictions.
    
    Args:
        pred_sin, pred_cos: Predicted sin/cos of course
        true_sin, true_cos: True sin/cos of course
    
    Returns:
        Array of angular errors in degrees
    """
    return angular_error_degrees(pred_sin, pred_cos, true_sin, true_cos)


def evaluate_predictions(
    pred: np.ndarray,
    true: np.ndarray,
    lon_mean: float,
    lon_std: float,
    lat_mean: float,
    lat_std: float,
    speed_mean: float,
    speed_std: float
) -> Dict[str, float]:
    """
    Evaluate predictions against ground truth.
    
    Assumes prediction format: [lon, lat, speed, sin_course, cos_course]
    
    Args:
        pred: Predicted values (N, 5)
        true: True values (N, 5)
        lon_mean, lon_std: Normalization params for longitude
        lat_mean, lat_std: Normalization params for latitude
        speed_mean, speed_std: Normalization params for speed
    
    Returns:
        Dictionary with metrics
    """
    # Denormalize lon, lat, speed
    pred_lon = pred[:, 0] * lon_std + lon_mean
    pred_lat = pred[:, 1] * lat_std + lat_mean
    pred_speed = pred[:, 2] * speed_std + speed_mean
    
    true_lon = true[:, 0] * lon_std + lon_mean
    true_lat = true[:, 1] * lat_std + lat_mean
    true_speed = true[:, 2] * speed_std + speed_mean
    
    # sin/cos are not normalized
    pred_sin_course = pred[:, 3]
    pred_cos_course = pred[:, 4]
    true_sin_course = true[:, 3]
    true_cos_course = true[:, 4]
    
    # Compute metrics
    pos_errors = compute_position_error_meters(pred_lon, pred_lat, true_lon, true_lat)
    speed_mae = compute_speed_mae(pred_speed, true_speed)
    course_errors = compute_course_angular_error(
        pred_sin_course, pred_cos_course, true_sin_course, true_cos_course
    )
    
    return {
        'position_error_m_mean': float(np.mean(pos_errors)),
        'position_error_m_std': float(np.std(pos_errors)),
        'position_error_m_median': float(np.median(pos_errors)),
        'position_error_m_p90': float(np.percentile(pos_errors, 90)),
        'speed_mae': speed_mae,
        'course_error_deg_mean': float(np.mean(course_errors)),
        'course_error_deg_std': float(np.std(course_errors)),
        'course_error_deg_median': float(np.median(course_errors)),
    }


def print_metrics(metrics: Dict[str, float], model_name: str = "Model") -> None:
    """Print metrics in a formatted way."""
    print(f"\n{'='*50}")
    print(f"Evaluation Results: {model_name}")
    print(f"{'='*50}")
    print(f"Position Error (meters):")
    print(f"  Mean:   {metrics['position_error_m_mean']:.2f}")
    print(f"  Std:    {metrics['position_error_m_std']:.2f}")
    print(f"  Median: {metrics['position_error_m_median']:.2f}")
    print(f"  P90:    {metrics['position_error_m_p90']:.2f}")
    print(f"\nSpeed MAE: {metrics['speed_mae']:.3f} knots")
    print(f"\nCourse Error (degrees):")
    print(f"  Mean:   {metrics['course_error_deg_mean']:.2f}")
    print(f"  Std:    {metrics['course_error_deg_std']:.2f}")
    print(f"  Median: {metrics['course_error_deg_median']:.2f}")
    print(f"{'='*50}\n")


# =============================================================================
# Multi-step Prediction Metrics (ADE, FDE)
# =============================================================================

def compute_ade(
    pred_lon: np.ndarray,
    pred_lat: np.ndarray,
    true_lon: np.ndarray,
    true_lat: np.ndarray
) -> float:
    """
    Compute Average Displacement Error (ADE) over the prediction horizon.
    
    ADE = mean of position errors across all timesteps and samples.
    
    Args:
        pred_lon, pred_lat: Predicted positions (N, horizon) in degrees
        true_lon, true_lat: True positions (N, horizon) in degrees
    
    Returns:
        ADE in meters
    """
    # Compute position error at each timestep
    errors = haversine_distance(pred_lon, pred_lat, true_lon, true_lat)
    return float(np.mean(errors))


def compute_fde(
    pred_lon: np.ndarray,
    pred_lat: np.ndarray,
    true_lon: np.ndarray,
    true_lat: np.ndarray
) -> float:
    """
    Compute Final Displacement Error (FDE) at the last prediction timestep.
    
    FDE = mean of position errors at the final timestep (t+H).
    
    Args:
        pred_lon, pred_lat: Predicted positions (N, horizon) in degrees
        true_lon, true_lat: True positions (N, horizon) in degrees
    
    Returns:
        FDE in meters
    """
    # Take only the last timestep
    pred_lon_final = pred_lon[:, -1]
    pred_lat_final = pred_lat[:, -1]
    true_lon_final = true_lon[:, -1]
    true_lat_final = true_lat[:, -1]
    
    errors = haversine_distance(pred_lon_final, pred_lat_final, true_lon_final, true_lat_final)
    return float(np.mean(errors))


def compute_per_step_errors(
    pred_lon: np.ndarray,
    pred_lat: np.ndarray,
    true_lon: np.ndarray,
    true_lat: np.ndarray
) -> np.ndarray:
    """
    Compute mean position error at each prediction step.
    
    Args:
        pred_lon, pred_lat: Predicted positions (N, horizon) in degrees
        true_lon, true_lat: True positions (N, horizon) in degrees
    
    Returns:
        Array of shape (horizon,) with mean error at each step
    """
    horizon = pred_lon.shape[1]
    per_step = np.zeros(horizon)
    
    for t in range(horizon):
        errors = haversine_distance(
            pred_lon[:, t], pred_lat[:, t],
            true_lon[:, t], true_lat[:, t]
        )
        per_step[t] = np.mean(errors)
    
    return per_step


def evaluate_multistep_predictions(
    pred: np.ndarray,
    true: np.ndarray,
    lon_mean: float,
    lon_std: float,
    lat_mean: float,
    lat_std: float,
    speed_mean: float,
    speed_std: float
) -> Dict[str, float]:
    """
    Evaluate multi-step predictions against ground truth.
    
    Assumes prediction format: (N, horizon, 5) where 5 = [lon, lat, speed, sin_course, cos_course]
    
    Args:
        pred: Predicted values (N, horizon, 5)
        true: True values (N, horizon, 5)
        Normalization parameters for lon, lat, speed
    
    Returns:
        Dictionary with multi-step metrics (ADE, FDE, per-step errors, etc.)
    """
    N, horizon, n_targets = pred.shape
    
    # Denormalize lon, lat, speed
    pred_lon = pred[:, :, 0] * lon_std + lon_mean
    pred_lat = pred[:, :, 1] * lat_std + lat_mean
    pred_speed = pred[:, :, 2] * speed_std + speed_mean
    
    true_lon = true[:, :, 0] * lon_std + lon_mean
    true_lat = true[:, :, 1] * lat_std + lat_mean
    true_speed = true[:, :, 2] * speed_std + speed_mean
    
    # sin/cos are not normalized
    pred_sin_course = pred[:, :, 3]
    pred_cos_course = pred[:, :, 4]
    true_sin_course = true[:, :, 3]
    true_cos_course = true[:, :, 4]
    
    # Compute trajectory metrics
    ade = compute_ade(pred_lon, pred_lat, true_lon, true_lat)
    fde = compute_fde(pred_lon, pred_lat, true_lon, true_lat)
    per_step_errors = compute_per_step_errors(pred_lon, pred_lat, true_lon, true_lat)
    
    # Compute speed MAE averaged over horizon
    speed_mae = float(np.mean(np.abs(pred_speed - true_speed)))
    
    # Compute course angular error averaged over horizon
    course_errors = angular_error_degrees(
        pred_sin_course.flatten(), pred_cos_course.flatten(),
        true_sin_course.flatten(), true_cos_course.flatten()
    )
    course_mae = float(np.mean(course_errors))
    
    metrics = {
        'ade_m': ade,
        'fde_m': fde,
        'speed_mae': speed_mae,
        'course_mae_deg': course_mae,
        'horizon': horizon,
        'n_samples': N
    }
    
    # Add per-step errors
    for t in range(horizon):
        metrics[f'error_step_{t+1}_m'] = float(per_step_errors[t])
    
    return metrics


def print_multistep_metrics(metrics: Dict[str, float], model_name: str = "Model") -> None:
    """Print multi-step metrics in a formatted way."""
    horizon = metrics.get('horizon', 0)
    
    print(f"\n{'='*60}")
    print(f"Multi-Step Evaluation Results: {model_name}")
    print(f"{'='*60}")
    print(f"Horizon: {horizon} steps")
    print(f"Samples: {metrics.get('n_samples', 'N/A')}")
    print(f"\nTrajectory Metrics:")
    print(f"  ADE (Average Displacement Error): {metrics['ade_m']:.2f} m")
    print(f"  FDE (Final Displacement Error):   {metrics['fde_m']:.2f} m")
    print(f"\nPer-Step Position Error (meters):")
    for t in range(horizon):
        key = f'error_step_{t+1}_m'
        if key in metrics:
            print(f"  Step {t+1}: {metrics[key]:.2f}")
    print(f"\nOther Metrics (averaged over horizon):")
    print(f"  Speed MAE:  {metrics['speed_mae']:.3f} knots")
    print(f"  Course MAE: {metrics['course_mae_deg']:.2f} degrees")
    print(f"{'='*60}\n")

