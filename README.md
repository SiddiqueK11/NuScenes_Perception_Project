# NuScenes Perception Project

A from-scratch implementation of core autonomous driving perception algorithms on the [nuScenes](https://www.nuscenes.org/) dataset, built as a portfolio project targeting robotics/SLAM internships.

All sensor fusion and transform math is implemented manually in NumPy — no devkit rendering helpers — to demonstrate a solid understanding of rigid-body transforms and sensor calibration.

---

## Setup

**Requirements:** Python 3.10+

```bash
python -m venv .venv
# Windows
.venv\Scripts\pip install -r requirements.txt
# Linux / macOS
.venv/bin/pip install -r requirements.txt
```

**Dataset:** Download the [nuScenes mini split](https://www.nuscenes.org/nuscenes) and extract it so the layout matches:

```
data/nuscenes/
├── maps/
├── samples/
├── sweeps/
└── v1.0-mini/      ← JSON metadata
```

Verify the setup:
```bash
python scripts/sanity_check.py
```

---

## Project Structure

```
NuScenes/
├── data/nuscenes/          ← dataset (not tracked by git)
├── notebooks/              ← exploratory analysis
├── outputs/                ← saved images / results (not tracked)
├── scripts/
│   ├── sanity_check.py             ← dataset loader verification
│   └── lidar_camera_projection.py  ← lidar-to-camera projection demo
├── src/
│   └── projection.py       ← reusable projection function
└── requirements.txt
```

---

## Progress

### Milestone 1 — Environment & Dataset Verification
**`scripts/sanity_check.py`**

Loads the nuScenes mini dataset and confirms access to:
- A keyframe sample and its metadata
- The LIDAR_TOP point cloud (printed shape, x/y/z ranges)
- The CAM_FRONT image

Saves a lidar bird's-eye view (`outputs/lidar_bev.png`) and the front camera image (`outputs/cam_front.jpg`).

---

### Milestone 2 — Lidar-to-Camera Projection
**`src/projection.py`** · **`scripts/lidar_camera_projection.py`**

Manual implementation of the full sensor fusion transform chain:

```
lidar sensor → ego (lidar ts) → global → ego (cam ts) → camera sensor → image pixels
```

Key implementation details:
- Quaternion-to-rotation-matrix conversion (`[w, x, y, z]` → 3×3 `R`) done inline with NumPy
- Separate ego poses used for the lidar and camera timestamps — the vehicle moves between them
- Forward pass: `p' = R · p + t`
- Inverse pass: `p = Rᵀ · (p' − t)` (rotation matrices are orthogonal so `R⁻¹ = Rᵀ`)
- Points behind the camera (`z ≤ 0`) and outside image bounds are filtered before projection
- Intrinsic projection: `[u, v] = K · [x, y, z]ᵀ`, then divide by `z`

**Usage:**

```bash
# Front camera, first scene
python scripts/lidar_camera_projection.py

# Choose camera channel
python scripts/lidar_camera_projection.py --channel CAM_BACK

# Choose scene and frame
python scripts/lidar_camera_projection.py --scene 1 --sample 3

# Tighter depth range for urban scenes
python scripts/lidar_camera_projection.py --max_depth 30
```

Output is saved to `outputs/lidar_proj_scene00_s00_CAM_FRONT.png` — points colored by depth using the `plasma` colormap (close = yellow, far = dark purple).

**Example result (CAM_FRONT, scene 0):** 3,067 lidar points projected, depth range 4.5 – 98.1 m.

---

## Roadmap

- [ ] 3D bounding box projection onto camera image
- [ ] Lidar point cloud accumulation across sweeps
- [ ] Bird's-eye view object detection baseline
- [ ] Depth estimation evaluation against projected lidar ground truth
- [ ] SLAM-style ego-motion estimation from consecutive frames
