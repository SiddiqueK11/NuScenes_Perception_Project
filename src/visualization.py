"""
Shared visualization helpers for NuScenes scripts.
"""

import io
from pathlib import Path
from typing import List

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _to_gif_frame(img: Image.Image, width: int) -> Image.Image:
    h = int(img.height * width / img.width)
    return img.resize((width, h), Image.LANCZOS).convert("RGB").quantize(colors=256)


def save_gif(frames: List[Image.Image], path: Path, width: int, duration_ms: int) -> None:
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
    size_mb = path.stat().st_size / 1_048_576
    print(f"GIF saved: {path}  ({size_mb:.1f} MB)")


def render_camera_frame(
    img: Image.Image,
    pts_2d: np.ndarray,
    depths: np.ndarray,
    boxes: list,
    channel: str,
    frame_idx: int,
    total: int,
    max_depth: float,
    dot_size: float = 2.0,
) -> Image.Image:
    """
    Render a single lidar-camera projection frame.

    Args:
        img:       PIL Image of the camera frame (background).
        pts_2d:    (2, N) array of projected lidar pixel coordinates.
        depths:    (N,) array of depth values for colormap scaling.
        boxes:     List of box dicts from project_boxes_to_camera.
        channel:   Camera channel name, used in the frame title.
        frame_idx: Zero-based index of this frame within the scene.
        total:     Total number of frames in the scene.
        max_depth: Colormap depth ceiling in metres.
        dot_size:  Scatter point size. Default 2.

    Returns:
        PIL Image of the rendered frame.
    """
    norm = mcolors.Normalize(vmin=0, vmax=max_depth, clip=True)
    cmap = plt.colormaps["plasma"]

    fig, ax = plt.subplots(figsize=(img.width / 96, img.height / 96), dpi=96)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.imshow(img)
    ax.set_xlim(0, img.width)
    ax.set_ylim(img.height, 0)

    sc = ax.scatter(
        pts_2d[0], pts_2d[1],
        c=depths, cmap=cmap, norm=norm,
        s=dot_size, linewidths=0, alpha=0.85, zorder=2,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01, aspect=30)
    cbar.set_label("depth (m)", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white")

    for box in boxes:
        c2d = box["corners_2d"]
        in_front = box["in_front"]
        color = box["color"]
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0),
                     (4, 5), (5, 6), (6, 7), (7, 4),
                     (0, 4), (1, 5), (2, 6), (3, 7)):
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


def combine_side_by_side(left: Image.Image, right: Image.Image, total_width: int) -> Image.Image:
    left_w = total_width // 2
    right_w = total_width - left_w
    left_h = int(left.height * left_w / left.width)
    right_h = int(right.height * right_w / right.width)
    out_h = max(left_h, right_h)

    left_resized = left.resize((left_w, left_h), Image.LANCZOS)
    right_resized = right.resize((right_w, right_h), Image.LANCZOS)

    combined = Image.new("RGB", (left_w + right_w, out_h), "black")
    combined.paste(left_resized, (0, 0))
    combined.paste(right_resized, (left_w, 0))
    return combined
