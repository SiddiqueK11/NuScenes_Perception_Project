"""
Constant-velocity Kalman filter tracker for nuScenes BEV tracking.

Replaces CentroidTracker's greedy nearest-neighbor with:
  1. Predict step: propagate state forward using constant-velocity model
  2. Hungarian assignment on predicted-position distance matrix
  3. Update step: blend prediction with measurement via Kalman equations

State vector: [x, y, vx, vy]
Motion model: x += vx*dt,  y += vy*dt  (constant velocity)
Measurement:  [x, y] from BEV annotation centroids
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


@dataclass
class KalmanTrack:
    track_id: int
    category: str

    # State vector [x, y, vx, vy]: position and velocity in BEV
    state: np.ndarray       # shape (4,)

    # State covariance matrix (4x4): uncertainty in the state estimate
    P: np.ndarray           # shape (4, 4)

    # History for visualization (same interface as Track in tracker.py)
    positions: list = field(default_factory=list)     # [(x, y), ...]
    frame_indices: list = field(default_factory=list) # [int, ...]

    missed_frames: int = 0
    is_active: bool = True


class KalmanTracker:
    """
    Constant-velocity Kalman filter tracker with Hungarian assignment.

    Replaces CentroidTracker's greedy nearest-neighbor with:
      1. Predict step: propagate state forward using motion model
      2. Hungarian assignment on predicted-position distance matrix
      3. Update step: blend prediction with measurement

    State vector: [x, y, vx, vy]
    Motion model: constant velocity (x += vx*dt, y += vy*dt)
    Measurement: [x, y] from BEV annotation centroids
    """

    def __init__(self, dist_threshold: float = 4.0, max_missed: int = 5):
        self.dist_threshold = dist_threshold
        self.max_missed = max_missed
        self._next_id = 0
        self.tracks: list[KalmanTrack] = []

        # State transition matrix F (4x4): encodes x += vx*dt
        # Will be updated each frame with actual dt
        self.F = np.eye(4)

        # Measurement matrix H (2x4): we observe [x, y] only, not velocity
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)

        # Process noise Q (4x4): how much we trust the motion model
        # Higher = objects can accelerate/turn more between frames
        self.Q = np.diag([0.5, 0.5, 1.0, 1.0])

        # Measurement noise R (2x2): how much we trust detections
        # Low because nuScenes annotations are ground truth
        self.R = np.diag([0.25, 0.25])

    # internal helpers

    def _init_track(self, detection: dict, frame_idx: int) -> KalmanTrack:
        """Create a new KalmanTrack from a raw detection dict."""
        x, y = detection["center_xy"]
        state = np.array([x, y, 0.0, 0.0])
        # Large position uncertainty (1.0) and very large velocity uncertainty
        # (10.0): velocity is unobserved at birth so we start very uncertain.
        P = np.diag([1.0, 1.0, 10.0, 10.0])
        track = KalmanTrack(
            track_id=self._next_id,
            category=detection["category"],
            state=state,
            P=P,
            positions=[(x, y)],
            frame_indices=[frame_idx],
        )
        self._next_id += 1
        self.tracks.append(track)
        return track

    # main update

    def update(
        self,
        detections: list,
        frame_idx: int,
        dt: float = 0.5,
    ) -> list[KalmanTrack]:
        """
        Predict all active tracks forward, match to detections via Hungarian
        assignment, then run the Kalman update equation on each matched pair.

        Args:
            detections: List of dicts with 'center_xy' (x, y) and 'category'.
            frame_idx:  Frame index used for history recording.
            dt:         Seconds between keyframes (nuScenes default = 0.5 s).

        Returns:
            Full list of all KalmanTrack objects (active and inactive).
        """
        # Step 1: update F with actual dt so x += vx*dt is correct
        self.F[0, 2] = dt
        self.F[1, 3] = dt

        active = [t for t in self.tracks if t.is_active]

        # Step 2: predict every active track forward one time step
        for track in active:
            track.state = self.F @ track.state
            track.P     = self.F @ track.P @ self.F.T + self.Q

        # trivial cases
        if not active:
            for det in detections:
                self._init_track(det, frame_idx)
            return self.tracks

        if not detections:
            for t in active:
                t.missed_frames += 1
                if t.missed_frames > self.max_missed:
                    t.is_active = False
            return self.tracks

        # Step 3: build cost matrix from predicted (not last-seen) positions
        predicted_xy = np.array([[t.state[0], t.state[1]] for t in active])  # (M, 2)
        det_xy       = np.array([d["center_xy"] for d in detections])         # (N, 2)
        cost_matrix  = cdist(predicted_xy, det_xy)                            # (M, N)

        # Step 4: optimal one-to-one assignment (Hungarian algorithm)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_t: set[int] = set()
        matched_d: set[int] = set()

        # Step 5: run Kalman update for each assignment within the gate
        for ti, di in zip(row_ind, col_ind):
            if cost_matrix[ti, di] >= self.dist_threshold:
                continue  # reject: predicted position too far from detection

            track = active[ti]
            z = np.array(detections[di]["center_xy"], dtype=float)

            # Innovation: difference between measurement and prediction
            y = z - self.H @ track.state

            # Innovation covariance: uncertainty in the innovation
            S = self.H @ track.P @ self.H.T + self.R

            # Kalman gain: weight given to the measurement vs the prediction
            K = track.P @ self.H.T @ np.linalg.inv(S)

            # State update: blend prediction with measurement
            track.state = track.state + K @ y

            # Covariance update: uncertainty shrinks after a measurement
            track.P = (np.eye(4) - K @ self.H) @ track.P

            # Record filtered position (not raw measurement) in history
            track.positions.append((float(track.state[0]), float(track.state[1])))
            track.frame_indices.append(frame_idx)
            track.missed_frames = 0

            matched_t.add(ti)
            matched_d.add(di)

        # Step 6: unmatched tracks accumulate misses; deactivate if too old
        for ti, t in enumerate(active):
            if ti not in matched_t:
                t.missed_frames += 1
                if t.missed_frames > self.max_missed:
                    t.is_active = False

        # Step 7: unmatched detections spawn new tracks
        for di, det in enumerate(detections):
            if di not in matched_d:
                self._init_track(det, frame_idx)

        return self.tracks

    def get_active_tracks(self) -> list[KalmanTrack]:
        """Return only the currently active tracks."""
        return [t for t in self.tracks if t.is_active]
