"""
Demo: overlay lidar depth on a camera image.

Run from project root:
    python scripts/lidar_camera_projection.py
    python scripts/lidar_camera_projection.py --channel CAM_FRONT_LEFT
    python scripts/lidar_camera_projection.py --scene 1  --channel CAM_BACK
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATAROOT = PROJECT_ROOT / "data" / "nuscenes"
VERSION  = "v1.0-mini"
OUTPUTS  = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

VALID_CHANNELS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK",  "CAM_BACK_LEFT",  "CAM_BACK_RIGHT",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scene",   type=int, default=0,
                   help="Scene index (0-based, default 0)")
    p.add_argument("--sample",  type=int, default=0,
                   help="Sample index within scene (default 0 = first keyframe)")
    p.add_argument("--channel", default="CAM_FRONT", choices=VALID_CHANNELS)
    p.add_argument("--max_depth", type=float, default=50.0,
                   help="Clip colormap at this depth in metres (default 50)")
    p.add_argument("--dot_size", type=float, default=2.0,
                   help="Scatter dot size (default 2)")
    return p.parse_args()


def get_sample_token(nusc, scene_idx: int, sample_idx: int) -> str:
    scene  = nusc.scene[scene_idx]
    token  = scene["first_sample_token"]
    for _ in range(sample_idx):
        s     = nusc.get("sample", token)
        token = s["next"]
        if not token:
            raise ValueError(
                f"Scene {scene_idx} has fewer than {sample_idx + 1} samples."
            )
    return token


def render_overlay(img, pts_2d, depths, channel, max_depth, dot_size, out_path):
    norm   = mcolors.Normalize(vmin=0, vmax=max_depth, clip=True)
    cmap   = plt.colormaps["plasma"]

    fig, ax = plt.subplots(figsize=(img.width / 96, img.height / 96), dpi=96)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.imshow(img)
    sc = ax.scatter(
        pts_2d[0], pts_2d[1],
        c=depths, cmap=cmap, norm=norm,
        s=dot_size, linewidths=0, alpha=0.85,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01, aspect=30)
    cbar.set_label("depth (m)", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white")
    ax.set_title(f"Lidar -> {channel}", color="white", fontsize=10, pad=4)
    ax.axis("off")
    fig.patch.set_facecolor("black")

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def main():
    args = parse_args()

    from nuscenes.nuscenes import NuScenes
    from src.projection import project_lidar_to_camera

    print(f"Loading {VERSION} ...")
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=False)

    token = get_sample_token(nusc, args.scene, args.sample)
    print(f"Sample token : {token}")
    print(f"Camera       : {args.channel}")

    img, pts_2d, depths = project_lidar_to_camera(nusc, token, args.channel)

    print(f"Points on image  : {pts_2d.shape[1]:,}")
    print(f"Depth range      : {depths.min():.1f} - {depths.max():.1f} m")

    stem    = f"lidar_proj_scene{args.scene:02d}_s{args.sample:02d}_{args.channel}"
    out     = OUTPUTS / f"{stem}.png"
    render_overlay(img, pts_2d, depths, args.channel, args.max_depth, args.dot_size, out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
