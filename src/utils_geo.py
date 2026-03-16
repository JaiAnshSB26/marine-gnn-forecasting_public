"""
Geo utilities for maritime trajectory prediction.
Contains functions for:
- Haversine distance calculation
- Angle conversions (degrees <-> radians, sin/cos encoding)
- Angular error computation
"""

import numpy as np
from typing import Tuple, Union

# Earth radius in meters
EARTH_RADIUS_M = 6_371_000


def haversine_distance(
    lon1: Union[float, np.ndarray],
    lat1: Union[float, np.ndarray],
    lon2: Union[float, np.ndarray],
    lat2: Union[float, np.ndarray]
) -> Union[float, np.ndarray]:
    """
    Calculate the great-circle distance between two points on the Earth.
    
    Args:
        lon1, lat1: Longitude and latitude of point 1 (in degrees)
        lon2, lat2: Longitude and latitude of point 2 (in degrees)
    
    Returns:
        Distance in meters
    """
    # Convert to radians
    lon1_rad = np.radians(lon1)
    lat1_rad = np.radians(lat1)
    lon2_rad = np.radians(lon2)
    lat2_rad = np.radians(lat2)
    
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return EARTH_RADIUS_M * c


def degrees_to_sincos(degrees: Union[float, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert angle in degrees to sin/cos encoding.
    
    Args:
        degrees: Angle(s) in degrees
    
    Returns:
        Tuple of (sin, cos) values
    """
    radians = np.radians(degrees)
    return np.sin(radians), np.cos(radians)


def sincos_to_degrees(sin_val: Union[float, np.ndarray], cos_val: Union[float, np.ndarray]) -> np.ndarray:
    """
    Convert sin/cos encoding back to degrees.
    
    Args:
        sin_val: Sine value(s)
        cos_val: Cosine value(s)
    
    Returns:
        Angle(s) in degrees [0, 360)
    """
    radians = np.arctan2(sin_val, cos_val)
    degrees = np.degrees(radians)
    # Normalize to [0, 360)
    return np.mod(degrees, 360)


def angular_error_degrees(
    pred_sin: Union[float, np.ndarray],
    pred_cos: Union[float, np.ndarray],
    true_sin: Union[float, np.ndarray],
    true_cos: Union[float, np.ndarray]
) -> np.ndarray:
    """
    Compute the smallest angular difference between predicted and true angles.
    
    Args:
        pred_sin, pred_cos: Predicted sin/cos values
        true_sin, true_cos: True sin/cos values
    
    Returns:
        Angular error in degrees [0, 180]
    """
    pred_rad = np.arctan2(pred_sin, pred_cos)
    true_rad = np.arctan2(true_sin, true_cos)
    
    diff = pred_rad - true_rad
    # Wrap to [-pi, pi]
    diff = np.arctan2(np.sin(diff), np.cos(diff))
    
    return np.abs(np.degrees(diff))


def compute_velocity(
    lon1: float, lat1: float, t1: float,
    lon2: float, lat2: float, t2: float
) -> Tuple[float, float]:
    """
    Compute velocity components (m/s) from two consecutive points.
    
    Args:
        lon1, lat1, t1: First point (lon, lat in degrees; t in ms)
        lon2, lat2, t2: Second point
    
    Returns:
        Tuple of (vx, vy) in m/s (approximate local tangent plane)
    """
    dt = (t2 - t1) / 1000.0  # ms to seconds
    if dt <= 0:
        return 0.0, 0.0
    
    # Approximate meters per degree at this latitude
    lat_mid = (lat1 + lat2) / 2
    m_per_deg_lon = EARTH_RADIUS_M * np.cos(np.radians(lat_mid)) * np.pi / 180
    m_per_deg_lat = EARTH_RADIUS_M * np.pi / 180
    
    dx = (lon2 - lon1) * m_per_deg_lon
    dy = (lat2 - lat1) * m_per_deg_lat
    
    vx = dx / dt
    vy = dy / dt
    
    return vx, vy


def extrapolate_position(
    lon: float, lat: float, vx: float, vy: float, dt_seconds: float
) -> Tuple[float, float]:
    """
    Extrapolate position given velocity and time delta.
    
    Args:
        lon, lat: Current position in degrees
        vx, vy: Velocity in m/s
        dt_seconds: Time delta in seconds
    
    Returns:
        Tuple of (new_lon, new_lat) in degrees
    """
    # Approximate meters per degree at this latitude
    m_per_deg_lon = EARTH_RADIUS_M * np.cos(np.radians(lat)) * np.pi / 180
    m_per_deg_lat = EARTH_RADIUS_M * np.pi / 180
    
    dlon = (vx * dt_seconds) / m_per_deg_lon
    dlat = (vy * dt_seconds) / m_per_deg_lat
    
    return lon + dlon, lat + dlat
