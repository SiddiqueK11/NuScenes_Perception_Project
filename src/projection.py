"""
Lidar-to-camera projection using only numpy.

Transform chain:
    lidar sensor -> ego (lidar ts) -> global -> ego (cam ts) -> cam sensor -> pixels
"""

from pathlib import Path

import numpy as np
from PIL import Image

from src.utils import CATEGORY_COLORS


def _quat_to_rot(q) -> np.ndarray:
    """Quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),   2*(x*z + y*w)],
        [  2*(x*y + z*w), 1 - 2*(x*x + z*z),   2*(y*z - x*w)],
        [  2*(x*z - y*w),   2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _sensor_to_world(pts: np.ndarray, cs: dict, ep: dict) -> np.ndarray:
    """Apply calibrated_sensor then ego_pose (both forward) to (3, N) points."""
    R_s2e = _quat_to_rot(cs["rotation"])
    t_s2e = np.array(cs["translation"], dtype=np.float64)
    R_e2g = _quat_to_rot(ep["rotation"])
    t_e2g = np.array(ep["translation"], dtype=np.float64)

    pts = R_s2e @ pts + t_s2e[:, None]   # sensor to ego
    pts = R_e2g @ pts + t_e2g[:, None]   # ego to global
    return pts


def _world_to_sensor(pts: np.ndarray, cs: dict, ep: dict) -> np.ndarray:
    """Apply inverse ego_pose then inverse calibrated_sensor to (3, N) points."""
    R_e2g = _quat_to_rot(ep["rotation"])
    t_e2g = np.array(ep["translation"], dtype=np.float64)
    R_s2e = _quat_to_rot(cs["rotation"])
    t_s2e = np.array(cs["translation"], dtype=np.float64)

    pts = R_e2g.T @ (pts - t_e2g[:, None])   # global to ego
    pts = R_s2e.T @ (pts - t_s2e[:, None])   # ego to sensor
    return pts


def project_lidar_to_camera(
    nusc,
    sample_token: str,
    camera_channel: str = "CAM_FRONT",
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """
    Project the lidar point cloud for a sample onto a camera image.

    Parameters
    ----------
    nusc            : NuScenes instance
    sample_token    : 32-char hex token identifying the sample
    camera_channel  : one of CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT,
                      CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT

    Returns
    -------
    img     : PIL Image (the camera frame, unmodified)
    pts_2d  : float64 array (2, N), (u, v) pixel coordinates of projected points
    depths  : float64 array (N,), metric depth in the camera frame [meters]
    """
    sample = nusc.get("sample", sample_token)

    # fetch sample_data records
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cam_sd   = nusc.get("sample_data", sample["data"][camera_channel])

    # fetch calibration + pose records
    lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    lidar_ep = nusc.get("ego_pose",          lidar_sd["ego_pose_token"])
    cam_cs   = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    cam_ep   = nusc.get("ego_pose",          cam_sd["ego_pose_token"])

    # load raw lidar point cloud: (x, y, z, intensity, ring) per point
    pcd_path = Path(nusc.dataroot) / lidar_sd["filename"]
    raw = np.fromfile(str(pcd_path), dtype=np.float32).reshape(-1, 5)
    pts = raw[:, :3].T.astype(np.float64)  # (3, N)

    # full transform chain
    # steps 1+2: lidar sensor -> ego (lidar ts) -> global
    pts = _sensor_to_world(pts, lidar_cs, lidar_ep)

    # steps 3+4: global -> ego (cam ts) -> camera sensor
    pts = _world_to_sensor(pts, cam_cs, cam_ep)

    # drop points behind the camera (z <= 0 in camera frame)
    front = pts[2, :] > 0
    pts   = pts[:, front]

    # perspective projection
    K      = np.array(cam_cs["camera_intrinsic"], dtype=np.float64)  # (3, 3)
    depths = pts[2, :].copy()
    proj   = K @ pts                           # (3, N)
    pts_2d = proj[:2, :] / proj[2, :]          # (2, N)  u = proj[0]/z, v = proj[1]/z

    # drop points outside the image frame
    img  = Image.open(Path(nusc.dataroot) / cam_sd["filename"])
    W, H = img.size
    inside = (
        (pts_2d[0, :] >= 0) & (pts_2d[0, :] < W) &
        (pts_2d[1, :] >= 0) & (pts_2d[1, :] < H)
    )
    pts_2d = pts_2d[:, inside]
    depths = depths[inside]

    return img, pts_2d, depths


# 3D box projection

# Corner index pairs for all 12 edges of a cuboid.
# Corners are ordered (matches nuScenes Box.corners()):
#   front face (x+): 0 (+y,+z)  1 (-y,+z)  2 (-y,-z)  3 (+y,-z)
#   back  face (x-): 4 (+y,+z)  5 (-y,+z)  6 (-y,-z)  7 (+y,-z)
BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # front face
    (4, 5), (5, 6), (6, 7), (7, 4),  # back face
    (0, 4), (1, 5), (2, 6), (3, 7),  # lateral connectors
]

def _category_color(name: str) -> str:
    for prefix, color in CATEGORY_COLORS.items():
        if name.startswith(prefix):
            return color
    return "#FFFFFF"


def _box_corners_global(center, wlh, rotation_q) -> np.ndarray:
    """Return the 8 corners of a 3D box in global frame, shape (3, 8)."""
    w, l, h = wlh
    xl = l / 2 * np.array([ 1,  1,  1,  1, -1, -1, -1, -1])
    yw = w / 2 * np.array([ 1, -1, -1,  1,  1, -1, -1,  1])
    zh = h / 2 * np.array([ 1,  1, -1, -1,  1,  1, -1, -1])
    local = np.vstack([xl, yw, zh])  # (3, 8)
    return _quat_to_rot(rotation_q) @ local + np.array(center, dtype=np.float64)[:, None]


def project_boxes_to_camera(
    nusc,
    sample_token: str,
    camera_channel: str = "CAM_FRONT",
) -> list:
    """
    Project ground-truth 3D annotation boxes onto a camera image.

    Only annotations where at least one corner has z > 0 in the camera frame
    are returned. Per-edge visibility is tracked separately so the caller can
    skip edges whose endpoints are behind the camera rather than drawing
    distorted lines.

    Returns a list of dicts:
        corners_2d : (2, 8) float64, pixel (u, v) for every corner
        in_front   : (8,)   bool, True when that corner has z > 0 in cam frame
        color      : str, matplotlib color string
        category   : str, full nuScenes category name
    """
    sample = nusc.get("sample", sample_token)
    cam_sd = nusc.get("sample_data", sample["data"][camera_channel])
    cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    cam_ep = nusc.get("ego_pose",          cam_sd["ego_pose_token"])
    K      = np.array(cam_cs["camera_intrinsic"], dtype=np.float64)

    result = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)

        # global corners to camera frame via the same inverse chain as lidar
        corners_g = _box_corners_global(
            ann["translation"], ann["size"], ann["rotation"]
        )
        corners_c = _world_to_sensor(corners_g, cam_cs, cam_ep)  # (3, 8)

        in_front = corners_c[2, :] > 0
        if not np.any(in_front):
            continue

        # The epsilon guard below keeps the division safe for near-zero z, but
        # the K @ corners_c numerator still uses raw depth, so UV coordinates
        # for behind-camera corners are meaningless. That is fine here: the
        # in_front mask prevents those edges from being drawn.
        z          = np.where(np.abs(corners_c[2, :]) > 1e-6, corners_c[2, :], 1e-6)
        proj       = K @ corners_c              # (3, 8)
        corners_2d = proj[:2, :] / z            # (2, 8)

        result.append({
            "corners_2d": corners_2d,
            "in_front":   in_front,
            "color":      _category_color(ann["category_name"]),
            "category":   ann["category_name"],
        })

    return result
