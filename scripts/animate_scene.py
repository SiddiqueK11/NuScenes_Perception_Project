"""
Render lidar-to-camera projection for every keyframe in a scene.
Saves individual PNGs and a single animated GIF.

Run from project root:
    python scripts/animate_scene.py
    python scripts/animate_scene.py --scene 2 --channel CAM_FRONT_LEFT
    python scripts/animate_scene.py --max_depth 30 --gif_duration 300
"""

import argparse
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_keyframe_tokens  # noqa: E402
from src.visualization import render_camera_frame, save_gif  # noqa: E402

DATAROOT = PROJECT_ROOT / "data" / "nuscenes"
VERSION  = "v1.0-mini"
OUTPUTS  = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

VALID_CHANNELS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK",  "CAM_BACK_LEFT",  "CAM_BACK_RIGHT",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Animate lidar-to-camera projection across all keyframes in a scene."
    )
    p.add_argument("--scene",        type=int,   default=0,
                   help="Scene index 0-9 (default 0)")
    p.add_argument("--channel",      default="CAM_FRONT", choices=VALID_CHANNELS)
    p.add_argument("--max_depth",    type=float, default=50.0,
                   help="Colormap depth ceiling in metres (default 50)")
    p.add_argument("--dot_size",     type=float, default=2.0,
                   help="Scatter dot size for PNGs (default 2)")
    p.add_argument("--gif_width",    type=int,   default=960,
                   help="Output GIF width in pixels (default 960)")
    p.add_argument("--gif_duration", type=int,   default=500,
                   help="Duration per GIF frame in ms (default 500 = 2 fps, matching capture rate)")
    return p.parse_args()


def main():
    args = parse_args()

    from nuscenes.nuscenes import NuScenes
    from src.projection import project_lidar_to_camera, project_boxes_to_camera

    nusc   = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=False)
    scene  = nusc.scene[args.scene]
    tokens = get_keyframe_tokens(nusc, scene["token"])

    print(f"Scene {args.scene}: {scene['name']}  ({len(tokens)} keyframes)")
    print(f"Channel : {args.channel}")
    print(f"Output  : outputs/scene{args.scene:02d}_{args.channel}/")
    print()

    out_dir = OUTPUTS / f"scene{args.scene:02d}_{args.channel}"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []

    for i, token in enumerate(tokens):
        img, pts_2d, depths = project_lidar_to_camera(nusc, token, args.channel)
        boxes               = project_boxes_to_camera(nusc, token, args.channel)
        frame = render_camera_frame(
            img, pts_2d, depths, boxes, args.channel,
            i, len(tokens), args.max_depth, args.dot_size,
        )

        png_path = out_dir / f"frame_{i:03d}.png"
        frame.save(png_path)
        frames.append(frame)

        print(f"  [{i + 1:2d}/{len(tokens)}]  {pts_2d.shape[1]:,} pts  "
              f"{len(boxes)} boxes  depth {depths.min():.1f}-{depths.max():.1f}m  "
              f"{png_path.name}")

    print()
    gif_path = OUTPUTS / f"scene{args.scene:02d}_{args.channel}.gif"
    save_gif(frames, gif_path, args.gif_width, args.gif_duration)
    print(f"PNGs saved: {out_dir}  ({len(frames)} files)")


if __name__ == "__main__":
    main()
