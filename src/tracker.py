"""
Classical BEV centroid tracker: greedy nearest-neighbor matching across keyframes.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class Track:
    track_id: int
    category: str
    positions: list = field(default_factory=list)     # [(x, y), ...] in global BEV
    frame_indices: list = field(default_factory=list) # frame number for each position
    missed_frames: int = 0
    is_active: bool = True


class CentroidTracker:
    """
    Maintains a set of Track objects and matches incoming detections to them
    using greedy nearest-neighbor in BEV space.
    """

    def __init__(self, dist_threshold: float = 2.0, max_missed: int = 3):
        self.dist_threshold = dist_threshold
        self.max_missed = max_missed
        self._next_id = 0
        self.tracks: list[Track] = []

    def update(self, detections: list, frame_idx: int) -> list[Track]:
        """
        Match a new set of BEV detections to existing active tracks, then
        handle unmatched tracks and unmatched detections.

        detections : list of dicts, each with:
            center_xy  : (x, y) float tuple — global BEV position
            category   : nuScenes category string

        Matching logic (greedy nearest-neighbor):
          1. Build an M×N Euclidean distance matrix (M active tracks, N detections).
          2. Find the globally smallest entry in the matrix.
             If it is below dist_threshold, commit that track-detection pair:
             update the track's position list, reset its missed_frames to 0,
             then set the matched row and column to inf so they cannot be
             used again.
          3. Repeat step 2 until no remaining entry is below dist_threshold.
          4. Any track that was not matched gains one missed_frames count.
             Tracks that exceed max_missed consecutive misses are deactivated.
          5. Any detection that was not matched spawns a new Track.

        Returns the full list of all Track objects (active and inactive).
        """
        active = [t for t in self.tracks if t.is_active]

        # ── trivial cases ──────────────────────────────────────────────────────
        if not active:
            for det in detections:
                self._spawn(det, frame_idx)
            return self.tracks

        if not detections:
            for t in active:
                t.missed_frames += 1
                if t.missed_frames > self.max_missed:
                    t.is_active = False
            return self.tracks

        # ── build distance matrix ──────────────────────────────────────────────
        track_xy = np.array([t.positions[-1] for t in active])        # (M, 2)
        det_xy   = np.array([d["center_xy"]   for d in detections])   # (N, 2)
        dist_mat = cdist(track_xy, det_xy)                             # (M, N)

        matched_t = set()
        matched_d = set()
        work      = dist_mat.copy()

        # ── greedy matching ────────────────────────────────────────────────────
        while True:
            min_val = work.min()
            if min_val > self.dist_threshold:
                break
            ti, di = np.unravel_index(work.argmin(), work.shape)
            active[ti].positions.append(detections[di]["center_xy"])
            active[ti].frame_indices.append(frame_idx)
            active[ti].missed_frames = 0
            matched_t.add(ti)
            matched_d.add(di)
            work[ti, :] = np.inf   # prevent re-matching this track
            work[:, di] = np.inf   # prevent re-matching this detection

        # ── unmatched tracks: accumulate misses ────────────────────────────────
        for ti, t in enumerate(active):
            if ti not in matched_t:
                t.missed_frames += 1
                if t.missed_frames > self.max_missed:
                    t.is_active = False

        # ── unmatched detections: new tracks ───────────────────────────────────
        for di, det in enumerate(detections):
            if di not in matched_d:
                self._spawn(det, frame_idx)

        return self.tracks

    def _spawn(self, det: dict, frame_idx: int) -> None:
        self.tracks.append(Track(
            track_id=self._next_id,
            category=det["category"],
            positions=[det["center_xy"]],
            frame_indices=[frame_idx],
        ))
        self._next_id += 1
