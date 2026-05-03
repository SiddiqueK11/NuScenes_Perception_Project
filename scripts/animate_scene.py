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

from src.projection import BOX_EDGES  # noqa: E402  (needs sys.path set first)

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


# ── scene traversal ────────────────────────────────────────────────────────────

def get_keyframe_tokens(nusc, scene_idx: int) -> list:
    """Walk the sample linked-list and return tokens in temporal order."""
    tokens = []
    token = nusc.scene[scene_idx]["first_sample_token"]
    while token:
        tokens.append(token)
        token = nusc.get("sample", token)["next"]
    return tokens


# ── per-frame rendering ────────────────────────────────────────────────────────

def render_frame(img, pts_2d, depths, boxes, channel, frame_idx, total,
                 max_depth, dot_size) -> Image.Image:
    """
    Render depth-colored lidar overlay + 3D box wireframes on the camera image.
    Returns a PIL Image via an in-memory buffer (no temp files; figure closed immediately).
    """
    norm = mcolors.Normalize(vmin=0, vmax=max_depth, clip=True)
    cmap = plt.colormaps["plasma"]

    fig, ax = plt.subplots(figsize=(img.width / 96, img.height / 96), dpi=96)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.imshow(img)

    # lock view to the image extent — scatter/line artists won't expand it
    ax.set_xlim(0, img.width)
    ax.set_ylim(img.height, 0)

    # ── lidar depth overlay ────────────────────────────────────────────────────
    sc = ax.scatter(
        pts_2d[0], pts_2d[1],
        c=depths, cmap=cmap, norm=norm,
        s=dot_size, linewidths=0, alpha=0.85, zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01, aspect=30)
    cbar.set_label("depth (m)", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white")

    # ── 3D box wireframes ──────────────────────────────────────────────────────
    for box in boxes:
        c2d      = box["corners_2d"]   # (2, 8)
        in_front = box["in_front"]     # (8,) bool
        color    = box["color"]
        for i, j in BOX_EDGES:
            # only draw an edge when both endpoints are in front of the camera
            if in_front[i] and in_front[j]:
                ax.plot(
                    [c2d[0, i], c2d[0, j]],
                    [c2d[1, i], c2d[1, j]],
                    color=color, linewidth=1.5, alpha=0.9,
                    solid_capstyle="round", zorder=3,
                )

    ax.set_title(f"{channel}  [{frame_idx + 1}/{total}]",
                 color="white", fontsize=10, pad=4)
    ax.axis("off")
    fig.patch.set_facecolor("black")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── GIF assembly ───────────────────────────────────────────────────────────────

def _to_gif_frame(img: Image.Image, width: int) -> Image.Image:
    """Resize to target width and quantize to 256 colours for GIF encoding."""
    h = int(img.height * width / img.width)
    return img.resize((width, h), Image.LANCZOS).convert("RGB").quantize(colors=256)


def save_gif(frames: list, path: Path, width: int, duration_ms: int) -> None:
    print(f"  quantizing {len(frames)} frames to {width}px wide palette images...")
    gif_frames = [_to_gif_frame(f, width) for f in frames]
    gif_frames[0].save(
        path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    from nuscenes.nuscenes import NuScenes
    from src.projection import project_lidar_to_camera, project_boxes_to_camera

    nusc   = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=False)
    scene  = nusc.scene[args.scene]
    tokens = get_keyframe_tokens(nusc, args.scene)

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
        frame = render_frame(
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

    size_mb = gif_path.stat().st_size / 1_048_576
    print(f"GIF saved: {gif_path}  ({size_mb:.1f} MB)")
    print(f"PNGs saved: {out_dir}  ({len(frames)} files)")


if __name__ == "__main__":
    main()
