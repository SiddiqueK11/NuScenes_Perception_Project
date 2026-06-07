"""
Shared utilities for the nuScenes perception pipeline.
"""
from __future__ import annotations
from nuscenes.nuscenes import NuScenes


# Authoritative nuScenes category color map.
# Used for both camera overlay (projection.py) and BEV display
# (bev_tracker.py). Single source of truth, do not redefine
# locally in scripts.
CATEGORY_COLORS: dict[str, str] = {
    "vehicle.car":                "#4FC3F7",
    "vehicle.truck":              "#0288D1",
    "vehicle.bus":                "#0D47A1",
    "vehicle.motorcycle":         "#00E5FF",
    "vehicle.bicycle":            "#FFD600",
    "vehicle.trailer":            "#81D4FA",
    "vehicle.construction":       "#1565C0",
    "vehicle.emergency":          "#FF1744",
    "human.pedestrian":           "#69F0AE",
    "movable_object.barrier":     "#FF9100",
    "movable_object.trafficcone": "#FF3D00",
    "movable_object":             "#BCAAA4",
    "static_object":              "#FFF176",
    "animal":                     "#EA80FC",
}


def get_keyframe_tokens(nusc: NuScenes, scene_token: str) -> list[str]:
    """
    Return an ordered list of sample tokens for a scene.

    Traverses the linked-list structure of nuScenes samples
    (each sample has a 'next' pointer) from first_sample_token
    to the end of the scene.

    Args:
        nusc: Initialised NuScenes instance.
        scene_token: Token identifying the scene.

    Returns:
        List of sample tokens in chronological order.
    """
    scene = nusc.get("scene", scene_token)
    tokens: list[str] = []
    token = scene["first_sample_token"]
    while token:
        tokens.append(token)
        sample = nusc.get("sample", token)
        token = sample["next"]
    return tokens
