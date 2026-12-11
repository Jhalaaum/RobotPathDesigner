"""Experimental pose-uncertainty model for Robot Path Designer.

Covariance is in image-aligned WORLD axes (mm, mm, radians).  Public results
are standard deviations in the robot's final forward/lateral frame. This
is a ranking hypothesis, not calibrated reliability or a collision guarantee.
"""
from dataclasses import dataclass
import math
import numpy as np
from actions import Drive, Turn, LineTrack, TrackToIntersection


@dataclass(frozen=True)
class Uncertainty:
    forward_mm: float
    lateral_mm: float
    heading_deg: float


@dataclass(frozen=True)
class UncertaintyParameters:
    initial_forward_mm: float = 3.0
    initial_lateral_mm: float = 3.0
    initial_heading_deg: float = 0.5
    drive_relative_std: float = 0.012
    drive_lateral_std_per_sqrt_mm: float = 0.15
    drive_heading_std_per_sqrt_mm_deg: float = 0.018
    turn_base_std_deg: float = 0.25
    turn_relative_std: float = 0.006
    turn_pivot_std_mm: float = 0.65
    tracking_lateral_floor_mm: float = 2.0
    tracking_heading_floor_deg: float = 0.6
    tracking_convergence_mm: float = 125.0
    junction_forward_floor_mm: float = 5.0


@dataclass(frozen=True)
class RouteUncertainty:
    final: Uncertainty
    peak_position_mm: float
    peak_heading_deg: float
    final_heading_deg: float


def _world_basis(heading_deg):
    a = math.radians(heading_deg)
    c, s = math.cos(a), math.sin(a)
    # columns = chassis forward, chassis right (Qt coordinates y down)
    return np.array([[c, -s], [s, c]], dtype=float)


def _stats(P, heading_deg):
    R = _world_basis(heading_deg)
    local = R.T @ P[:2, :2] @ R
    return Uncertainty(math.sqrt(max(0., local[0, 0])),
                       math.sqrt(max(0., local[1, 1])),
                       math.degrees(math.sqrt(max(0., P[2, 2]))))


def _initial_cov(heading_deg, params):
    for name, val in vars(params).items():
        if not math.isfinite(val) or val < 0:
            raise ValueError(f'Uncertainty parameter {name} must be finite and nonnegative')
    if params.tracking_convergence_mm <= 0:
        raise ValueError('tracking_convergence_mm must be positive')
    R = _world_basis(heading_deg)
    P = np.zeros((3, 3), dtype=float)
    P[:2, :2] = R @ np.diag([params.initial_forward_mm ** 2,
                             params.initial_lateral_mm ** 2]) @ R.T
    P[2, 2] = math.radians(params.initial_heading_deg) ** 2
    return P


def _drive(P, heading_deg, distance_mm, params):
    d = float(distance_mm)
    a = math.radians(heading_deg)
    c, s = math.cos(a), math.sin(a)
    F = np.eye(3)
    F[0, 2] = -d * s
    F[1, 2] = d * c
    R = _world_basis(heading_deg)
    # A distance-dependent standard deviation, with independent per-move noise.
    q_fwd = (params.drive_relative_std * abs(d)) ** 2
    q_lat = params.drive_lateral_std_per_sqrt_mm ** 2 * abs(d)
    Q = np.zeros((3, 3))
    Q[:2, :2] = R @ np.diag([q_fwd, q_lat]) @ R.T
    Q[2, 2] = math.radians(params.drive_heading_std_per_sqrt_mm_deg) ** 2 * abs(d)
    return F @ P @ F.T + Q


def _turn(P, angle_deg, params):
    a = abs(float(angle_deg))
    Q = np.diag([params.turn_pivot_std_mm ** 2 if a else 0.,
                 params.turn_pivot_std_mm ** 2 if a else 0.,
                 math.radians(params.turn_base_std_deg + params.turn_relative_std * a) ** 2 if a else 0.])
    return P + Q


def _correct(P, heading_deg, distance_mm, params, junction=False):
    """Heuristic measurement update: reduce lateral/heading SD gradually.

    Forward uncertainty is only reduced at a known junction. Full covariance is
    scaled consistently so cross-covariances also shrink. Floors prevent an
    unrealistic certainty collapse.
    """
    basis = _world_basis(heading_deg)
    T = np.eye(3)
    T[:2, :2] = basis
    local = T.T @ P @ T
    sd = np.sqrt(np.maximum(0., np.diag(local)))
    fraction = math.exp(-abs(distance_mm) / params.tracking_convergence_mm)
    desired_lateral = params.tracking_lateral_floor_mm + max(0, sd[1] - params.tracking_lateral_floor_mm) * fraction
    floor_heading = math.radians(params.tracking_heading_floor_deg)
    desired_heading = floor_heading + max(0, sd[2] - floor_heading) * fraction
    desired = [sd[0], min(sd[1], desired_lateral), min(sd[2], desired_heading)]
    if junction:
        desired[0] = min(sd[0], params.junction_forward_floor_mm)
    factors = [new / old if old > 1e-12 else 1. for new, old in zip(desired, sd)]
    S = np.diag(factors)
    corrected = T @ S @ local @ S @ T.T
    return (corrected + corrected.T) / 2


def predict_route_uncertainty(start, actions, params=None):
    """Propagate uncertainty through ideal Turn, Drive and LineTrack actions.

    Coordinates from `start` are only used for heading; actions have distances
    in mm. Tracks are approximated straight, as in the current planner.
    `TrackToIntersection` is assumed to correctly identify the intended junction.
    """
    params = params or UncertaintyParameters()
    heading = float(start.heading)
    P = _initial_cov(heading, params)
    initial = _stats(P, heading)
    peak_pos = math.hypot(initial.forward_mm, initial.lateral_mm)
    peak_heading = initial.heading_deg
    for action in actions:
        if isinstance(action, Turn):
            P = _turn(P, action.angle, params)
            heading = (heading + action.angle + 180) % 360 - 180
        elif isinstance(action, LineTrack):
            P = _drive(P, heading, action.distance, params)
            P = _correct(P, heading, action.distance, params,
                         junction=isinstance(action, TrackToIntersection))
        elif isinstance(action, Drive):
            P = _drive(P, heading, action.distance, params)
        else:
            raise NotImplementedError(f'Unsupported uncertainty action: {type(action).__name__}')
        stat = _stats(P, heading)
        peak_pos = max(peak_pos, math.hypot(stat.forward_mm, stat.lateral_mm))
        peak_heading = max(peak_heading, stat.heading_deg)
    return RouteUncertainty(_stats(P, heading), peak_pos, peak_heading, heading)
