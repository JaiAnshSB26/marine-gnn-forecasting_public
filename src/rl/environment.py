"""
Maritime Collision Avoidance Environment for Reinforcement Learning.

Simulates two-vessel encounters where an RL agent controls one vessel
(the "own ship") and must avoid collision with a "target vessel" that
follows its original trajectory.

State:
    - Own ship: lon, lat, speed, course (sin/cos), heading
    - Target ship: lon, lat, speed, course (sin/cos), heading
    - Relative: distance, bearing, relative speed, CPA estimate
    - MLP collision probability (from pretrained classifier)

Actions (discrete, 9):
    Course change × Speed change
    Course: {-15°, 0°, +15°}  ×  Speed: {-2 knots, 0, +2 knots}

Reward:
    - Large negative reward for collision (dist < 2000m)
    - Negative reward for entering warning zone (dist < 5000m)
    - Small negative reward per step for route deviation
    - Positive reward for maintaining safe distance
    - Bonus for reaching destination (end of episode)

Episode ends when:
    - Collision occurs (dist < 2000m)
    - Maximum steps reached (horizon completed)
    - Vessels move out of interaction range (dist > 15000m)

Integrates with existing LSTM predictions and MLP collision classifier.
"""

import numpy as np
import math
from typing import Tuple, Optional, Dict


EARTH_RADIUS_M = 6_371_000
COLLISION_DIST_M = 2000
WARNING_DIST_M = 5000
SAFE_DIST_M = 8000
INTERACTION_DIST_M = 15000
KNOT_TO_MS = 0.514444  # 1 knot = 0.514444 m/s
TIME_STEP_S = 120       # 2-minute steps (matches our data)

# Speed bounds (knots)
MIN_SPEED_KNOTS = 2.0
MAX_SPEED_KNOTS = 24.0


def haversine_distance(lon1, lat1, lon2, lat2):
    """Haversine distance in meters between two points (degrees)."""
    lon1_r, lat1_r = math.radians(lon1), math.radians(lat1)
    lon2_r, lat2_r = math.radians(lon2), math.radians(lat2)
    dlon = lon2_r - lon1_r
    dlat = lat2_r - lat1_r
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    return EARTH_RADIUS_M * 2 * math.asin(math.sqrt(min(a, 1.0)))


def move_vessel(lon, lat, speed_knots, course_deg, dt_s=TIME_STEP_S):
    """
    Move a vessel forward by dt_s seconds at given speed and course.
    Returns new (lon, lat) in degrees.
    Uses flat-earth approximation (valid for short distances in Aegean Sea).
    """
    speed_ms = speed_knots * KNOT_TO_MS
    dist_m = speed_ms * dt_s

    course_rad = math.radians(course_deg)
    # North = 0°, East = 90°
    dy = dist_m * math.cos(course_rad)  # meters north
    dx = dist_m * math.sin(course_rad)  # meters east

    # Convert meters to degrees
    dlat = dy / 111_320.0
    dlon = dx / (111_320.0 * math.cos(math.radians(lat)))

    return lon + dlon, lat + dlat


def compute_bearing(lon1, lat1, lon2, lat2):
    """Bearing from point 1 to point 2 in degrees [0, 360)."""
    lon1_r, lat1_r = math.radians(lon1), math.radians(lat1)
    lon2_r, lat2_r = math.radians(lon2), math.radians(lat2)
    dlon = lon2_r - lon1_r
    x = math.sin(dlon) * math.cos(lat2_r)
    y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlon)
    bearing = math.degrees(math.atan2(x, y))
    return bearing % 360


def estimate_cpa(lon1, lat1, spd1, crs1, lon2, lat2, spd2, crs2):
    """
    Estimate Closest Point of Approach (CPA) distance and time.
    Uses linear extrapolation (works for short horizons).
    Returns (cpa_distance_m, cpa_time_steps).
    """
    # Convert to velocity components (m/s)
    vx1 = spd1 * KNOT_TO_MS * math.sin(math.radians(crs1))
    vy1 = spd1 * KNOT_TO_MS * math.cos(math.radians(crs1))
    vx2 = spd2 * KNOT_TO_MS * math.sin(math.radians(crs2))
    vy2 = spd2 * KNOT_TO_MS * math.cos(math.radians(crs2))

    # Relative position in meters (approx)
    dx = (lon2 - lon1) * 111_320.0 * math.cos(math.radians((lat1 + lat2) / 2))
    dy = (lat2 - lat1) * 111_320.0

    # Relative velocity
    dvx = vx2 - vx1
    dvy = vy2 - vy1

    dv2 = dvx * dvx + dvy * dvy
    if dv2 < 1e-6:
        # Parallel courses, same speed
        return math.sqrt(dx * dx + dy * dy), 0.0

    # Time of CPA
    t_cpa = -(dx * dvx + dy * dvy) / dv2
    t_cpa = max(t_cpa, 0.0)  # Only future CPA matters

    # CPA position
    cpa_dx = dx + dvx * t_cpa
    cpa_dy = dy + dvy * t_cpa
    cpa_dist = math.sqrt(cpa_dx * cpa_dx + cpa_dy * cpa_dy)

    # Convert time to steps
    t_steps = t_cpa / TIME_STEP_S

    return cpa_dist, t_steps


class MaritimeCollisionAvoidanceEnv:
    """
    Gym-like environment for maritime collision avoidance.
    
    The agent controls 'own_ship' and must avoid 'target_ship'
    which follows a fixed trajectory.
    """

    # 9 discrete actions: 3 course changes × 3 speed changes
    COURSE_CHANGES = [-15.0, 0.0, 15.0]   # degrees
    SPEED_CHANGES = [-2.0, 0.0, 2.0]       # knots
    N_ACTIONS = len(COURSE_CHANGES) * len(SPEED_CHANGES)  # 9
    STATE_DIM = 16  # see _get_state()

    def __init__(
        self,
        max_steps: int = 30,
        collision_penalty: float = -100.0,
        warning_penalty: float = -10.0,
        safe_reward: float = 1.0,
        deviation_penalty_factor: float = -0.5,
        destination_bonus: float = 20.0,
        seed: Optional[int] = None,
    ):
        self.max_steps = max_steps
        self.collision_penalty = collision_penalty
        self.warning_penalty = warning_penalty
        self.safe_reward = safe_reward
        self.deviation_penalty_factor = deviation_penalty_factor
        self.destination_bonus = destination_bonus
        self.rng = np.random.RandomState(seed)

        # Will be set by reset()
        self.own_ship = None
        self.target_ship = None
        self.target_trajectory = None
        self.original_course = None
        self.original_speed = None
        self.step_count = 0
        self.done = False
        self.cumulative_deviation = 0.0

    def reset(self, scenario: Optional[Dict] = None) -> np.ndarray:
        """
        Reset environment with a new encounter scenario.
        
        If scenario is None, generates a random encounter.
        scenario can specify: own_lon, own_lat, own_speed, own_course,
                             tgt_lon, tgt_lat, tgt_speed, tgt_course
        """
        self.step_count = 0
        self.done = False
        self.cumulative_deviation = 0.0

        if scenario is not None:
            self.own_ship = {
                'lon': scenario['own_lon'],
                'lat': scenario['own_lat'],
                'speed': scenario['own_speed'],
                'course': scenario['own_course'],
            }
            self.target_ship = {
                'lon': scenario['tgt_lon'],
                'lat': scenario['tgt_lat'],
                'speed': scenario['tgt_speed'],
                'course': scenario['tgt_course'],
            }
        else:
            self._generate_random_encounter()

        self.original_course = self.own_ship['course']
        self.original_speed = self.own_ship['speed']

        # Pre-compute target trajectory (target doesn't change course)
        self.target_trajectory = self._compute_target_trajectory()

        return self._get_state()

    def _generate_random_encounter(self):
        """Generate a random two-vessel encounter in the Aegean Sea."""
        # Center of our dataset area
        center_lon = 24.99 + self.rng.uniform(-0.5, 0.5)
        center_lat = 37.59 + self.rng.uniform(-0.2, 0.2)

        # Own ship: random position and heading
        own_course = self.rng.uniform(0, 360)
        own_speed = self.rng.uniform(8, 16)

        # Place own ship at some offset from center
        offset_dist = self.rng.uniform(3000, 8000)  # meters
        offset_angle = self.rng.uniform(0, 360)
        own_lon, own_lat = move_vessel(
            center_lon, center_lat, 0, 0, dt_s=0
        )
        # Move own ship to offset position
        own_lon = center_lon + (offset_dist * math.sin(math.radians(offset_angle))) / (111_320 * math.cos(math.radians(center_lat)))
        own_lat = center_lat + (offset_dist * math.cos(math.radians(offset_angle))) / 111_320

        self.own_ship = {
            'lon': own_lon, 'lat': own_lat,
            'speed': own_speed, 'course': own_course,
        }

        # Target ship: placed so it will come close to own ship
        # Compute where own ship will be in ~10 steps
        future_lon, future_lat = own_lon, own_lat
        for _ in range(10):
            future_lon, future_lat = move_vessel(future_lon, future_lat, own_speed, own_course)

        # Place target so it converges toward that future point
        tgt_offset = self.rng.uniform(3000, 10000)
        tgt_angle = self.rng.uniform(0, 360)
        tgt_lon = future_lon + (tgt_offset * math.sin(math.radians(tgt_angle))) / (111_320 * math.cos(math.radians(future_lat)))
        tgt_lat = future_lat + (tgt_offset * math.cos(math.radians(tgt_angle))) / 111_320

        # Target course: roughly toward the convergence point
        bearing_to_future = compute_bearing(tgt_lon, tgt_lat, future_lon, future_lat)
        tgt_course = bearing_to_future + self.rng.uniform(-30, 30)
        tgt_course = tgt_course % 360

        tgt_speed = self.rng.uniform(8, 16)

        self.target_ship = {
            'lon': tgt_lon, 'lat': tgt_lat,
            'speed': tgt_speed, 'course': tgt_course,
        }

    def _compute_target_trajectory(self):
        """Pre-compute target vessel's trajectory (it doesn't deviate)."""
        traj = []
        lon, lat = self.target_ship['lon'], self.target_ship['lat']
        spd, crs = self.target_ship['speed'], self.target_ship['course']
        for _ in range(self.max_steps + 1):
            traj.append((lon, lat, spd, crs))
            lon, lat = move_vessel(lon, lat, spd, crs)
        return traj

    def _get_state(self) -> np.ndarray:
        """
        Build the state vector (16 dimensions):
        
        Own ship (6):
          [0] speed (normalized by MAX_SPEED)
          [1] sin(course)
          [2] cos(course)
          [3] sin(heading deviation from original)
          [4] cos(heading deviation from original)
          [5] speed deviation from original (normalized)
          
        Target ship (4):
          [6] target speed (normalized)
          [7] sin(target course)
          [8] cos(target course)
          [9] target distance (normalized by INTERACTION_DIST)
          
        Relative (6):
          [10] sin(bearing to target)
          [11] cos(bearing to target)
          [12] relative speed (closing rate, normalized)
          [13] CPA distance (normalized by INTERACTION_DIST)
          [14] CPA time (normalized by max_steps)
          [15] time remaining (normalized)
        """
        own = self.own_ship
        tgt_lon, tgt_lat, tgt_spd, tgt_crs = self.target_trajectory[self.step_count]

        dist = haversine_distance(own['lon'], own['lat'], tgt_lon, tgt_lat)
        bearing = compute_bearing(own['lon'], own['lat'], tgt_lon, tgt_lat)
        cpa_dist, cpa_time = estimate_cpa(
            own['lon'], own['lat'], own['speed'], own['course'],
            tgt_lon, tgt_lat, tgt_spd, tgt_crs
        )

        course_dev = own['course'] - self.original_course
        speed_dev = own['speed'] - self.original_speed

        state = np.array([
            # Own ship
            own['speed'] / MAX_SPEED_KNOTS,
            math.sin(math.radians(own['course'])),
            math.cos(math.radians(own['course'])),
            math.sin(math.radians(course_dev)),
            math.cos(math.radians(course_dev)),
            speed_dev / MAX_SPEED_KNOTS,
            # Target ship
            tgt_spd / MAX_SPEED_KNOTS,
            math.sin(math.radians(tgt_crs)),
            math.cos(math.radians(tgt_crs)),
            min(dist / INTERACTION_DIST_M, 2.0),
            # Relative
            math.sin(math.radians(bearing)),
            math.cos(math.radians(bearing)),
            (own['speed'] - tgt_spd) * math.cos(math.radians(bearing - own['course'])) / MAX_SPEED_KNOTS,
            min(cpa_dist / INTERACTION_DIST_M, 2.0),
            min(cpa_time / self.max_steps, 2.0),
            (self.max_steps - self.step_count) / self.max_steps,
        ], dtype=np.float32)

        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one action and advance the simulation by one timestep.
        
        Args:
            action: integer in [0, N_ACTIONS) encoding course and speed change
            
        Returns:
            state, reward, done, info
        """
        assert 0 <= action < self.N_ACTIONS, f"Invalid action {action}"
        assert not self.done, "Episode already done, call reset()"

        # Decode action
        course_idx = action // len(self.SPEED_CHANGES)
        speed_idx = action % len(self.SPEED_CHANGES)
        course_change = self.COURSE_CHANGES[course_idx]
        speed_change = self.SPEED_CHANGES[speed_idx]

        # Apply action to own ship
        new_course = (self.own_ship['course'] + course_change) % 360
        new_speed = np.clip(
            self.own_ship['speed'] + speed_change,
            MIN_SPEED_KNOTS, MAX_SPEED_KNOTS
        )

        self.own_ship['course'] = new_course
        self.own_ship['speed'] = float(new_speed)

        # Move own ship
        new_lon, new_lat = move_vessel(
            self.own_ship['lon'], self.own_ship['lat'],
            self.own_ship['speed'], self.own_ship['course']
        )
        self.own_ship['lon'] = new_lon
        self.own_ship['lat'] = new_lat

        self.step_count += 1

        # Get target position at current step
        tgt_lon, tgt_lat, _, _ = self.target_trajectory[self.step_count]

        # Compute distance
        dist = haversine_distance(new_lon, new_lat, tgt_lon, tgt_lat)

        # Track deviation from original course
        course_dev = abs(self.own_ship['course'] - self.original_course)
        if course_dev > 180:
            course_dev = 360 - course_dev
        speed_dev = abs(self.own_ship['speed'] - self.original_speed)
        self.cumulative_deviation += course_dev / 180.0 + speed_dev / MAX_SPEED_KNOTS

        # Compute reward
        reward = 0.0
        info = {'distance': dist, 'step': self.step_count}

        if dist < COLLISION_DIST_M:
            reward = self.collision_penalty
            self.done = True
            info['outcome'] = 'collision'
        elif dist < WARNING_DIST_M:
            reward = self.warning_penalty * (1.0 - dist / WARNING_DIST_M)
            info['outcome'] = 'warning'
        else:
            reward = self.safe_reward
            info['outcome'] = 'safe'

        # Deviation penalty (small, continuous)
        deviation_cost = self.deviation_penalty_factor * (
            course_dev / 180.0 + speed_dev / MAX_SPEED_KNOTS
        )
        reward += deviation_cost

        # Check if episode ends
        if self.step_count >= self.max_steps:
            self.done = True
            if dist >= SAFE_DIST_M:
                reward += self.destination_bonus
            info['outcome'] = info.get('outcome', 'timeout')

        if dist > INTERACTION_DIST_M * 1.5:
            self.done = True
            reward += self.destination_bonus * 0.5
            info['outcome'] = 'separated'

        state = self._get_state() if not self.done else np.zeros(self.STATE_DIM, dtype=np.float32)

        return state, reward, self.done, info

    def create_scenario_from_graph(self, graph_dict: Dict) -> Dict:
        """
        Create an RL scenario from an existing collision graph.
        
        Extracts the initial positions and velocities of both vessels
        from the graph's node features (using the first observed node
        of each vessel).
        
        Args:
            graph_dict: A graph from our collision dataset
            
        Returns:
            scenario dict for reset()
        """
        feats = graph_dict['node_features'].numpy()  # (32, 11)
        # Vessel A: nodes 0-15, Vessel B: nodes 16-31
        # First observed node of each vessel
        node_a = feats[0]   # vessel A, first timestep
        node_b = feats[16]  # vessel B, first timestep

        # Features: lon, lat, speed, sin_course, cos_course, is_virtual,
        #           vessel_id, time_norm, dist_norm, rel_lon, rel_lat
        # These are NORMALIZED — we need to denormalize
        # Use the normalization stats from our dataset
        # (hardcoded from training set statistics)
        lon_mean, lon_std = 24.9956, 0.8572
        lat_mean, lat_std = 37.5930, 0.3333
        spd_mean, spd_std = 11.5292, 2.6689

        def denorm(node):
            lon = node[0] * lon_std + lon_mean
            lat = node[1] * lat_std + lat_mean
            speed = node[2] * spd_std + spd_mean
            course = math.degrees(math.atan2(node[3], node[4])) % 360
            return lon, lat, speed, course

        a_lon, a_lat, a_spd, a_crs = denorm(node_a)
        b_lon, b_lat, b_spd, b_crs = denorm(node_b)

        return {
            'own_lon': a_lon, 'own_lat': a_lat,
            'own_speed': a_spd, 'own_course': a_crs,
            'tgt_lon': b_lon, 'tgt_lat': b_lat,
            'tgt_speed': b_spd, 'tgt_course': b_crs,
        }


def generate_training_scenarios(n_scenarios: int = 1000, seed: int = 42) -> list:
    """
    Generate a diverse set of encounter scenarios for RL training.
    
    Creates a mix of:
    - Head-on encounters (most dangerous)
    - Crossing encounters (common)
    - Overtaking encounters (slower closing speed)
    - Near-miss scenarios (just outside warning zone)
    """
    rng = np.random.RandomState(seed)
    scenarios = []

    for i in range(n_scenarios):
        center_lon = 24.99 + rng.uniform(-0.5, 0.5)
        center_lat = 37.59 + rng.uniform(-0.2, 0.2)

        encounter_type = rng.choice(['head_on', 'crossing', 'overtaking', 'near_miss'],
                                     p=[0.35, 0.35, 0.15, 0.15])

        own_speed = rng.uniform(8, 16)
        tgt_speed = rng.uniform(8, 16)
        own_course = rng.uniform(0, 360)

        # Separation: 5-12 km initially
        sep_dist = rng.uniform(5000, 12000)

        if encounter_type == 'head_on':
            # Target coming from opposite direction
            tgt_course = (own_course + 180 + rng.uniform(-20, 20)) % 360
            bearing_to_tgt = own_course + rng.uniform(-10, 10)

        elif encounter_type == 'crossing':
            # Target crossing from side
            side = rng.choice([-1, 1])
            tgt_course = (own_course + side * rng.uniform(60, 120)) % 360
            bearing_to_tgt = own_course + side * rng.uniform(20, 60)

        elif encounter_type == 'overtaking':
            # Target ahead, similar course but slower
            tgt_course = (own_course + rng.uniform(-15, 15)) % 360
            tgt_speed = own_speed * rng.uniform(0.4, 0.7)
            bearing_to_tgt = own_course + rng.uniform(-5, 5)

        else:  # near_miss
            # Carefully constructed to pass close but not collide
            tgt_course = (own_course + rng.uniform(90, 270)) % 360
            bearing_to_tgt = own_course + rng.uniform(-30, 30)
            sep_dist = rng.uniform(6000, 9000)

        bearing_to_tgt = bearing_to_tgt % 360

        # Place own ship
        own_lon = center_lon
        own_lat = center_lat

        # Place target at computed bearing and distance
        tgt_lon = own_lon + (sep_dist * math.sin(math.radians(bearing_to_tgt))) / (111_320 * math.cos(math.radians(own_lat)))
        tgt_lat = own_lat + (sep_dist * math.cos(math.radians(bearing_to_tgt))) / 111_320

        scenarios.append({
            'own_lon': own_lon, 'own_lat': own_lat,
            'own_speed': own_speed, 'own_course': own_course,
            'tgt_lon': tgt_lon, 'tgt_lat': tgt_lat,
            'tgt_speed': tgt_speed, 'tgt_course': tgt_course % 360,
            'type': encounter_type,
        })

    return scenarios
