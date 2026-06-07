# NuScenes perception pipeline

A lidar-camera fusion and BEV tracking system built on the nuScenes autonomous driving dataset.

![BEV tracker synchronized with CAM_FRONT](assets/bev_tracks_scene00_combo_CAM_FRONT.gif)

---

## What this project does
I wanted to learn the fundamentals of Autonomy, Perception & Navigation and apply the theory I was learning to an actual project. This is quite basic, but it has taught me the fundamentals of perception on the NuScenes Dataset. Utilizing AI, I was able to design and understand the system while AI wrote the boilerplate code. 

A self-driving car's lidar and camera measure the world in fundamentally different ways. Lidar returns a sparse 3D point cloud with precise metric depth but no color or texture. A camera captures dense, rich imagery but has no depth. Building a perception system means working in both domains and knowing how to move between them, and the math that connects them matters.

This is a complete pipeline from raw nuScenes sensor data through lidar-camera projection, 3D annotation box rendering, and a classical BEV centroid tracker. Every transform is implemented in NumPy rather than relying on the nuScenes rendering helpers, so the underlying geometry is explicit. The final output is a synchronized animation showing global-frame object trajectories building up alongside the camera view, frame by frame.

---

## Pipeline overview

```
Raw nuScenes data
       |
       v
Lidar-camera projection          src/projection.py
  Transforms the full lidar sweep into camera pixels via a
  four-step chain through the global frame.
       |
       v
3D annotation box overlay        src/projection.py
  Projects ground-truth cuboid corners through the same chain
  and draws visible edges as color-coded wireframes.
       |
       v
BEV centroid tracker             src/tracker.py
  Matches annotation centroids across keyframes using greedy
  nearest-neighbor in global BEV space.
       |
       v
Trajectory visualization         src/visualization.py, scripts/bev_tracker.py
  Renders the ego path and per-object trajectories as an
  animated map, synchronized with the camera projection.
```

---

## Key technical decisions

**The timestamp problem.** Points are routed through the global frame rather than applying one direct lidar-to-camera transform. The lidar and camera do not capture at the same instant; timestamps in nuScenes can differ by tens of milliseconds, and at 50 km/h the ego vehicle travels roughly 70 cm in that window. Projecting with the wrong ego pose shifts every point by that motion error. Going through the global frame using each sensor's actual recorded pose accounts for the motion explicitly and gets the alignment right.

**The projection math.** Each step in the chain is a rotation-translation pair implemented as `R @ pts + t` and its inverse: lidar sensor -> ego (lidar timestamp) -> global -> ego (camera timestamp) -> camera sensor -> pixels. The final step multiplies by the 3x3 intrinsic matrix K, which encodes focal length and principal point. After that, the homogeneous divide by Z collapses 3D space to 2D pixels and discards depth entirely, which is exactly why lidar and camera are complementary. The camera cannot recover what the divide throws away, but the lidar never lost it.

**The tracker design.** Greedy nearest-neighbor was the obvious first step: a readable baseline for learning how ID tracking works. Nearest-neighbor breaks predictably. Two objects crossing paths swap IDs, an occluded pedestrian spawns a duplicate track on reappearance, and fast-moving vehicles can step outside the distance threshold in a single frame. Those failures are informative, and they motivated the constant-velocity Kalman filter variant in `src/kalman_tracker.py`.

---

## Visualizations

**Single-frame lidar projection.**

![Lidar projected onto CAM_FRONT, scene 0 frame 0](assets/lidar_proj_scene00_s00_CAM_FRONT.png)

Points cluster tightly on the truck body to the left and on the road surface ahead. The projection is validated by how precisely the depth-colored dots follow physical surfaces rather than floating in space.

**Animated projection with 3D box wireframes.**

![Animated lidar + boxes, scene 0 CAM_FRONT](assets/scene00_CAM_FRONT.gif)

Light-blue boxes track the parked truck and orange boxes follow the traffic cone line on the right. Partial boxes at the left edge are the frustum-clipping gap described above.

**Static BEV trajectory map.**

![BEV track map, scene 0](assets/bev_tracks_scene00.png)

The white line is the ego path through a Singapore urban intersection. Green pedestrian tracks cluster near the construction zone; the ego vehicle's right turn is visible in the curve of the trail.

**Kalman filter BEV tracker.**

![BEV track map, Kalman filter, scene 0](assets/bev_tracks_scene00_kalman.gif)

The Kalman filter tracker on the same scene. Each track is predicted forward before matching, so trajectories are smoother and fewer duplicate IDs appear on fast-moving objects.

**Synchronized BEV and camera.**

![BEV + CAM_FRONT synced GIF](assets/bev_tracks_scene00_combo_CAM_FRONT.gif)

Objects visible in the camera frame appear as dots growing a trajectory in the BEV panel at the same time step. The two views update together.

---

## Setup and usage

```bash
# 1. clone and create environment
git clone <repo-url>
cd NuScenes
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. download nuScenes v1.0-mini
#    Register at https://www.nuscenes.org and download:
#      - Metadata: v1.0-mini
#      - Sensor blobs: mini split
#    Extract so the layout is:
#      data/nuscenes/v1.0-mini/   (JSON files)
#      data/nuscenes/samples/
#      data/nuscenes/sweeps/

# 4. verify the dataset
python scripts/sanity_check.py

# 5. single-frame lidar-camera projection (static PNG)
python scripts/lidar_camera_projection.py --scene 0 --channel CAM_FRONT

# 6. animated projection with 3D boxes across all keyframes
python scripts/animate_scene.py --scene 0 --channel CAM_FRONT

# 7. BEV tracker, animated BEV GIF
python scripts/bev_tracker.py --scene 0

# 8. BEV tracker, synchronized BEV + camera GIF
python scripts/bev_tracker.py --scene 0 --camera_channel CAM_FRONT

# greedy nearest-neighbor baseline
python scripts/bev_tracker.py --scene 0 --tracker centroid

# constant-velocity Kalman filter with Hungarian assignment
python scripts/bev_tracker.py --scene 0 --tracker kalman

# either tracker with synchronized BEV and camera view
python scripts/bev_tracker.py --scene 0 --tracker kalman --camera_channel CAM_FRONT
```

---

## Tracker modes and what's next

The tracker supports two modes via the `--tracker` flag: the greedy nearest-neighbor baseline (`--tracker centroid`) and a constant-velocity Kalman filter (`--tracker kalman`). The Kalman version uses Hungarian assignment and a predict step to estimate where each object will be before searching for a match, which handles fast motion and short occlusions better than a fixed distance threshold. Running both on the same scene produces `bev_tracks_scene00_centroid.gif` and `bev_tracks_scene00_kalman.gif` for direct comparison.

The most immediate next step is replacing ground-truth annotations with real predicted detections, for example CenterPoint, which operates entirely in BEV and outputs a heatmap of object centers. That makes false-positive rate and ID-switch rate meaningful metrics rather than vacuous ones. Longer term, the most interesting direction is BEV feature fusion: projecting image feature maps into BEV space using these same calibrated transforms and concatenating them with the lidar BEV grid, which is the core idea behind architectures like BEVFusion.
