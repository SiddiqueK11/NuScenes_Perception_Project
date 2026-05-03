"""
BEV centroid tracking on nuScenes ground-truth annotations.

Produces:
    outputs/bev_tracks_scene{N}.png  — static full-scene trajectory map
    outputs/bev_tracks_scene{N}.gif  — animated frame-by-frame build-up

Run from project root:
    python scripts/bev_tracker.py
    python scripts/bev_tracker.py --scene 3
    python scripts/bev_tracker.py --dist_threshold 3.0 --max_missed 5
"""

import argparse
import io
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATAROOT = PROJECT_ROOT / "data" / "nuscenes"
VERSION  = "v1.0-mini"
OUTPUTS  = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

from src.tracker import CentroidTracker, Track  # noqa: E402
from src.projection import project_lidar_to_camera, project_boxes_to_camera  # noqa: E402
from src.visualization import combine_side_by_side, render_camera_frame, save_gif  # noqa: E402

VALID_CHANNELS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK",  "CAM_BACK_LEFT",  "CAM_BACK_RIGHT",
]


# ── category colours ───────────────────────────────────────────────────────────

_BEV_PALETTE = [
    ("vehicle.car",                 "#4A90D9"),   # blue
    ("vehicle.truck",               "#1A3A6E"),   # dark blue
    ("vehicle.bus",                 "#2C5282"),   # dark blue variant
    ("vehicle.motorcycle",          "#00CED1"),   # teal
    ("vehicle.bicycle",             "#FFD600"),   # amber
    ("vehicle.trailer",             "#5B8DB8"),   # steel blue
    ("vehicle.construction",        "#1A237E"),   # navy
    ("vehicle.emergency",           "#FF1744"),   # red
    ("human.pedestrian",            "#48BB78"),   # green
    ("movable_object.barrier",      "#9E9E9E"),   # grey
    ("movable_object.trafficcone",  "#FF9100"),   # orange
    ("movable_object",              "#D2B48C"),   # tan fallback
    ("static_object",               "#FFF176"),   # pale yellow
    ("animal",                      "#EA80FC"),   # purple
]


def _bev_color(category: str) -> str:
    for prefix, color in _BEV_PALETTE:
        if category.startswith(prefix):
            return color
    return "#FFFFFF"


def _short_label(category: str) -> str:
    """'human.pedestrian.adult' -> 'Pedestrian',  'vehicle.car' -> 'Car', etc."""
    parts = category.split(".")
    top   = parts[0]
    sub   = parts[1] if len(parts) > 1 else ""
    if top == "human":
        return "Pedestrian"
    if top == "vehicle":
        return sub.capitalize()
    if top in ("movable_object", "static_object"):
        return sub.replace("_", " ").capitalize()
    return category


# ── NuScenes helpers ───────────────────────────────────────────────────────────

def get_keyframe_tokens(nusc, scene_idx: int) -> list:
    tokens = []
    token  = nusc.scene[scene_idx]["first_sample_token"]
    while token:
        tokens.append(token)
        token = nusc.get("sample", token)["next"]
    return tokens


def get_ego_xy(nusc, sample: dict) -> tuple:
    """Global BEV (x, y) of the ego vehicle at this keyframe (from LIDAR_TOP ego pose)."""
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])
    return (ep["translation"][0], ep["translation"][1])


def get_detections(nusc, sample: dict) -> list:
    """All ground-truth annotation centroids in BEV for this keyframe."""
    return [
        {
            "center_xy": (
                nusc.get("sample_annotation", tok)["translation"][0],
                nusc.get("sample_annotation", tok)["translation"][1],
            ),
            "category": nusc.get("sample_annotation", tok)["category_name"],
        }
        for tok in sample["anns"]
    ]


# ── BEV rendering helpers ──────────────────────────────────────────────────────

def _scene_bounds(ego_path: list, tracks: list, padding: float = 20.0) -> tuple:
    """Axis-aligned bounding box over all positions, with padding."""
    all_x = [p[0] for p in ego_path]
    all_y = [p[1] for p in ego_path]
    for t in tracks:
        for p in t.positions:
            all_x.append(p[0])
            all_y.append(p[1])
    return (min(all_x) - padding, max(all_x) + padding,
            min(all_y) - padding, max(all_y) + padding)


def _draw_bev(ax, ego_path: list, tracks: list, up_to_frame: int) -> dict:
    """
    Draw ego trail and all track trajectories visible up to `up_to_frame` onto ax.
    Returns {short_label: color} for each category seen (used to build the legend).
    """
    # ego trail
    if ego_path:
        ex = [p[0] for p in ego_path]
        ey = [p[1] for p in ego_path]
        ax.plot(ex, ey, color="white", linewidth=1.5, alpha=0.65, zorder=2,
                label="Ego vehicle")
        ax.plot(ex[-1], ey[-1], "o", color="white", markersize=5, zorder=4)

    seen_categories = {}

    for track in tracks:
        if not track.frame_indices:
            continue

        fi   = np.array(track.frame_indices)
        mask = fi <= up_to_frame
        if not np.any(mask):
            continue

        vis   = [track.positions[i] for i, m in enumerate(mask) if m]
        color = _bev_color(track.category)
        seen_categories[_short_label(track.category)] = color

        xs = [p[0] for p in vis]
        ys = [p[1] for p in vis]

        if len(xs) > 1:
            ax.plot(xs, ys, color=color, linewidth=1.2, alpha=0.75, zorder=2)

        # dot at the last-seen position
        ax.scatter(xs[-1], ys[-1], color=color, s=14, linewidths=0, zorder=3)

        # track ID label at the midpoint of the visible trajectory
        mid = len(xs) // 2
        ax.text(xs[mid], ys[mid], str(track.track_id),
                color="white", fontsize=5.5, ha="center", va="center",
                fontweight="bold", zorder=5)

    return seen_categories


def _style_axes(ax, bounds: tuple, title: str) -> None:
    ax.set_facecolor("#0d1117")
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color="#aaaaaa", fontsize=9)
    ax.set_ylabel("y (m)", color="#aaaaaa", fontsize=9)
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#333333")
    ax.grid(True, color="#1a1f2e", linewidth=0.5, zorder=0)
    ax.set_title(title, color="white", fontsize=11, pad=10)


def _build_legend(seen_categories: dict) -> list:
    handles = [mpatches.Patch(color="white", label="Ego vehicle")]
    for label, color in sorted(seen_categories.items()):
        handles.append(mpatches.Patch(color=color, label=label))
    return handles


# ── outputs ────────────────────────────────────────────────────────────────────

def render_static_bev(
    all_tracks: list, ego_path: list, bounds: tuple,
    scene_name: str, n_frames: int, out_path: Path,
) -> None:
    n_unique = len(all_tracks)
    fig, ax = plt.subplots(figsize=(12, 12), facecolor="#0d1117")

    seen = _draw_bev(ax, ego_path, all_tracks, up_to_frame=n_frames - 1)
    _style_axes(ax, bounds, f"{scene_name}  —  {n_unique} unique tracks")

    handles = _build_legend(seen)
    ax.legend(handles=handles, loc="upper left",
              framealpha=0.35, facecolor="#0d1117",
              edgecolor="#555555", labelcolor="white", fontsize=9)

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"Static BEV: {out_path}")


def render_animated_bev(
    all_tracks: list, ego_path: list, bounds: tuple,
    scene_name: str, n_frames: int, out_path: Path,
    gif_width: int = 800, gif_duration: int = 200,
) -> None:
    print(f"  rendering {n_frames} GIF frames...")
    pil_frames = []

    for t in range(n_frames):
        fig, ax = plt.subplots(figsize=(8, 8), facecolor="#0d1117")
        seen = _draw_bev(ax, ego_path[: t + 1], all_tracks, up_to_frame=t)
        _style_axes(ax, bounds, f"{scene_name}  [{t + 1}/{n_frames}]")

        handles = _build_legend(seen)
        ax.legend(handles=handles, loc="upper left",
                  framealpha=0.30, facecolor="#0d1117",
                  edgecolor="#555555", labelcolor="white", fontsize=6)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        buf.seek(0)
        pil_frames.append(Image.open(buf).copy())

    save_gif(pil_frames, out_path, gif_width, gif_duration)


def render_synced_bev_camera(
    all_tracks: list,
    ego_path: list,
    bounds: tuple,
    scene_name: str,
    tokens: list,
    nusc,
    camera_channel: str,
    max_depth: float,
    out_path: Path,
    gif_width: int = 800,
    gif_duration: int = 200,
) -> None:
    print(f"  rendering {len(tokens)} synced GIF frames...")
    frames = []

    for t, token in enumerate(tokens):
        bev_fig, bev_ax = plt.subplots(figsize=(8, 8), facecolor="#0d1117")
        seen = _draw_bev(bev_ax, ego_path[: t + 1], all_tracks, up_to_frame=t)
        _style_axes(bev_ax, bounds, f"{scene_name}  [{t + 1}/{len(tokens)}]")
        handles = _build_legend(seen)
        bev_ax.legend(handles=handles, loc="upper left",
                      framealpha=0.30, facecolor="#0d1117",
                      edgecolor="#555555", labelcolor="white", fontsize=6)
        buf = io.BytesIO()
        bev_fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="#0d1117")
        plt.close(bev_fig)
        buf.seek(0)
        bev_img = Image.open(buf).copy()

        cam_img, pts_2d, depths = project_lidar_to_camera(nusc, token, camera_channel)
        boxes = project_boxes_to_camera(nusc, token, camera_channel)
        cam_img = render_camera_frame(
            cam_img, pts_2d, depths, boxes, camera_channel, t,
            len(tokens), max_depth,
        )

        combined = combine_side_by_side(bev_img, cam_img, gif_width)
        frames.append(combined)

    save_gif(frames, out_path, gif_width, gif_duration)


# ── summary ────────────────────────────────────────────────────────────────────

def print_summary(all_tracks: list, n_frames: int) -> None:
    lengths    = [len(t.positions) for t in all_tracks]
    avg_len    = np.mean(lengths) if lengths else 0.0
    full_scene = sum(1 for l in lengths if l == n_frames)

    print()
    print("Tracker summary")
    print(f"  Total unique tracks  : {len(all_tracks)}")
    print(f"  Avg track length     : {avg_len:.1f} frames  (scene = {n_frames} frames)")
    print(f"  Full-scene tracks    : {full_scene}")


# ── main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="BEV centroid tracking on nuScenes ground-truth annotations."
    )
    p.add_argument("--scene",          type=int,   default=0,
                   help="Scene index 0-9 (default 0)")
    p.add_argument("--dist_threshold", type=float, default=2.0,
                   help="Max centroid-to-centroid distance for a NN match in metres (default 2.0)")
    p.add_argument("--max_missed",     type=int,   default=3,
                   help="Consecutive missed frames before a track is killed (default 3)")
    p.add_argument("--camera_channel",  default=None, choices=VALID_CHANNELS,
                   help="Optional camera channel to render side-by-side with BEV")
    p.add_argument("--max_depth",      type=float, default=50.0,
                   help="Lidar depth colormap ceiling in metres (default 50)")
    p.add_argument("--gif_width",      type=int,   default=800,
                   help="Animated GIF width in pixels (default 800). If camera_channel is set, this is total combined width.")
    p.add_argument("--gif_duration",   type=int,   default=200,
                   help="Duration per GIF frame in ms, default 200 = 5 fps)")
    return p.parse_args()


def main():
    args = parse_args()

    from nuscenes.nuscenes import NuScenes
    nusc   = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=False)
    scene  = nusc.scene[args.scene]
    tokens = get_keyframe_tokens(nusc, args.scene)
    n      = len(tokens)

    print(f"Scene {args.scene}: {scene['name']}  ({n} keyframes)")
    print(f"dist_threshold={args.dist_threshold}m   max_missed={args.max_missed}")
    print()

    tracker  = CentroidTracker(args.dist_threshold, args.max_missed)
    ego_path = []

    for i, token in enumerate(tokens):
        sample = nusc.get("sample", token)
        ego_path.append(get_ego_xy(nusc, sample))
        dets = get_detections(nusc, sample)
        tracker.update(dets, frame_idx=i)
        n_active = sum(1 for t in tracker.tracks if t.is_active)
        print(f"  [{i + 1:2d}/{n}]  {len(dets):3d} dets  "
              f"{n_active:3d} active  {len(tracker.tracks):3d} total tracks")

    all_tracks = tracker.tracks
    bounds     = _scene_bounds(ego_path, all_tracks)

    print_summary(all_tracks, n)
    print()

    stem = f"bev_tracks_scene{args.scene:02d}"
    render_static_bev(all_tracks, ego_path, bounds, scene["name"], n,
                      OUTPUTS / f"{stem}.png")

    if args.camera_channel:
        print(f"Rendering synced BEV + camera view for {args.camera_channel}...")
        render_synced_bev_camera(
            all_tracks, ego_path, bounds, scene["name"], tokens, nusc,
            args.camera_channel, args.max_depth, OUTPUTS / f"{stem}_combo_{args.camera_channel}.gif",
            gif_width=args.gif_width, gif_duration=args.gif_duration,
        )
    else:
        render_animated_bev(all_tracks, ego_path, bounds, scene["name"], n,
                            OUTPUTS / f"{stem}.gif",
                            gif_width=args.gif_width,
                            gif_duration=args.gif_duration)


if __name__ == "__main__":
    main()
