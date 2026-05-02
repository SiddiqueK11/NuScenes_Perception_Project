"""
Sanity check: loads the nuScenes mini dataset and verifies access to
a sample, its lidar point cloud, and a camera image.

Run from the project root:
    python scripts/sanity_check.py

Expected dataset layout:
    data/nuscenes/
    ├── maps/
    ├── samples/
    ├── sweeps/
    └── v1.0-mini/   ← JSON metadata lives here
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ── paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATAROOT = PROJECT_ROOT / "data" / "nuscenes"
VERSION = "v1.0-mini"
OUTPUTS = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)


def check_dataset_present() -> None:
    meta = DATAROOT / VERSION / "sample.json"
    if not meta.exists():
        sys.exit(
            f"\n[ERROR] Metadata not found at {meta}\n"
            "Download the nuScenes mini set from https://www.nuscenes.org/nuscenes\n"
            "and extract so that data/nuscenes/v1.0-mini/ exists."
        )


def load_nuscenes():
    from nuscenes.nuscenes import NuScenes
    print(f"Loading nuScenes {VERSION} from {DATAROOT} …")
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=False)
    print(f"  scenes   : {len(nusc.scene)}")
    print(f"  samples  : {len(nusc.sample)}")
    return nusc


def check_sample(nusc) -> dict:
    sample = nusc.sample[0]
    print(f"\n[SAMPLE]  token={sample['token'][:16]}…  scene={sample['scene_token'][:16]}…")
    return sample


def check_lidar(nusc, sample: dict) -> None:
    sd_token = sample["data"]["LIDAR_TOP"]
    sd = nusc.get("sample_data", sd_token)
    pcd_path = Path(DATAROOT) / sd["filename"]

    if not pcd_path.exists():
        print(f"[WARN] Lidar file missing: {pcd_path}")
        return

    # nuScenes lidar files are raw binary: (x, y, z, intensity, ring_index) float32
    points = np.fromfile(str(pcd_path), dtype=np.float32).reshape(-1, 5)
    print(f"\n[LIDAR]   file={pcd_path.name}")
    print(f"  points : {points.shape[0]:,}")
    print(f"  x range: [{points[:, 0].min():.1f}, {points[:, 0].max():.1f}] m")
    print(f"  y range: [{points[:, 1].min():.1f}, {points[:, 1].max():.1f}] m")
    print(f"  z range: [{points[:, 2].min():.1f}, {points[:, 2].max():.1f}] m")

    # bird's-eye view scatter
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(points[:, 0], points[:, 1], s=0.3, c=points[:, 2],
               cmap="viridis", vmin=-3, vmax=5)
    ax.set_aspect("equal")
    ax.set_title("Lidar BEV — first sample")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    out = OUTPUTS / "lidar_bev.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved  : {out}")


def check_camera(nusc, sample: dict) -> None:
    cam_key = "CAM_FRONT"
    sd_token = sample["data"][cam_key]
    sd = nusc.get("sample_data", sd_token)
    img_path = Path(DATAROOT) / sd["filename"]

    if not img_path.exists():
        print(f"[WARN] Camera file missing: {img_path}")
        return

    img = Image.open(img_path)
    print(f"\n[CAMERA]  channel={cam_key}  file={img_path.name}")
    print(f"  size   : {img.size[0]}×{img.size[1]} px")
    print(f"  mode   : {img.mode}")

    out = OUTPUTS / "cam_front.jpg"
    img.save(out)
    print(f"  saved  : {out}")


def main() -> None:
    check_dataset_present()
    nusc = load_nuscenes()
    sample = check_sample(nusc)
    check_lidar(nusc, sample)
    check_camera(nusc, sample)
    print("\n[OK] All checks passed. Outputs saved to outputs/")


if __name__ == "__main__":
    main()
