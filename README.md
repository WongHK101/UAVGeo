# UAVGeo

**Benchmarking Geometric Accuracy in UAV Gaussian Splatting**

Two reconstructions can produce similar aerial images yet place the same surveyed
point at different coordinates. UAVGeo measures image quality, 3D position and
surface geometry using registered UAV photographs, GNSS check points and LiDAR.

[Dataset](#dataset) · [Evaluation guide](docs/evaluation.md) · [Scene definitions](configs/scenes.json) · [Results](results/) · [Renderer patches](patches/)

## Dataset

**[Download from Baidu Netdisk](https://pan.baidu.com/s/1HKhgqlhJM_2rDwUnPyY9lw)**

Request the access code by email (提取码可联系): <1047927843@qq.com> / <hhq@st.gxu.edu.cn>

The download includes UAV images, COLMAP cameras and poses, surveyed coordinates,
image annotations and LiDAR point clouds for all six survey areas. Copy the
`data/` folder to the repository root, keeping its [directory structure](docs/evaluation.md#input-layout).

## What the benchmark measures

| Product | Input to the evaluator | Main measures | Results |
|---|---|---|---|
| Rendered image | Full frames at held-out camera poses | PSNR ↑, SSIM ↑, LPIPS ↓ | [RGB](results/rgb.csv) |
| Check-point position | Predicted depths at surveyed targets marked in training and held-out images | Horizontal, vertical and 3D RMSE ↓ | [Position](results/checkpoints.csv) |
| Depth-derived surface | Back-projected depths from the same held-out cameras for every method in a scene | F@10 cm ↑, bidirectional distances ↓ | [Depth](results/heldout_depth.csv) |
| Native mesh | Each method's postprocessed triangle mesh | F@10 cm ↑, bidirectional distances ↓ | [Mesh](results/native_mesh.csv) |

A single similarity transform fitted to the control points registers all methods
in each scene. Check points do not participate in that fit. Both surface tracks
use the full LiDAR reference within the same horizontal rectangle, the same 5 cm
voxel grid and no additional alignment.

### How is depth read?

UAVGeo uses **Q50** for both check points and depth-derived surfaces. It selects
the first camera-axis depth reaching half the visible weight after sorting by
depth. At a subpixel mark, pool the four neighboring pixels' contributions
before taking the median. Mesh extraction keeps each method's own settings.

[Mean](results/mean_control.csv) is a paired control, not a competing method.
Across 21 model–scene pairs, Q50 reduced 3D check-point RMSE in 16 and increased
surface F@10 cm in all 21 (median gain 9.74 percentage points). For QGS both
readouts use primitive-center z, including on 3K. See the
[packet and renderer guide](docs/visibility.md) for capture and validation.

### Why use held-out views for depth?

The depth track asks how well a method recovers geometry at the same viewpoints
used to evaluate novel images. Those images are excluded from the image fitting
loss; all registered images contribute to shared structure from motion. The mesh
track instead evaluates the output of each method's own extraction pipeline,
including training-view fusion or field extraction.

**Rank methods within each track.** To see whether the ranking changes, compare
only methods that produce both surfaces. A score difference between tracks
combines camera coverage, representation and extraction choices.

With Mean fixed, sampling the same 100K 3DGS model from 2,196 training views instead
of 314 held-out views raised recall at 10 cm from 20.58% to 61.18%. Precision
changed from 12.77% to 12.85%. This [view-support comparison](results/view_support.csv)
changes both the number and placement of cameras. It is separate from the main results.
The two footprints share 3,081,767 horizontal 20 cm cells, or 97.13% of the
training footprint. The [evaluation guide](docs/evaluation.md#depth-derived-surfaces)
explains how to pair the two runs.

## Survey areas

| Scene | Evaluation area (m²) | Train / held-out views | Control / check points | Models / meshes evaluated |
|---|---:|---:|---:|---:|
| 3K | 3,709 | 82 / 12 | 5 / 4 | 10 / 9 |
| 5K | 6,065 | 88 / 13 | 6 / 4 | — |
| 10K | 8,457 | 854 / 122 | 6 / 4 | — |
| 20K | 21,736 | 260 / 38 | 5 / 4 | 6 / 5 |
| 50K | 58,225 | 1,932 / 276 | 12 / 11 | — |
| 100K | 126,844 | 2,196 / 314 | 11 / 10 | 5 / 4 |

The six overlapping survey areas contain 6,187 registered nadir and oblique
photographs and 46 distinct surveyed points. Roles are assigned per scene.
The method comparison uses 3K, 20K and 100K.

## Getting started

Clone the [UAVGeo repository](https://github.com/WongHK101/UAVGeo) and reproduce
the paired surface rankings with Python's standard library:

```sh
git clone https://github.com/WongHK101/UAVGeo.git
cd UAVGeo
python results/compare.py
```

For the evaluators, use a fresh Python environment (3.10–3.13). Run from the
repository root:

```sh
python -m pip install -r requirements.txt pytest
python -m uavgeo --help
python -m pytest -q
python code/gcp/check_packets.py
```

The [evaluation guide](docs/evaluation.md) describes the inputs for each command,
the coordinate and depth conventions, and additional RGB dependencies. The public
tree contains evaluation code, adapters, configuration and result tables. Original
photographs, survey and LiDAR files, model checkpoints, depth packets and
third-party weights are separate inputs. The comparisons and CPU tests above
require none of them.

## Reading the results

There are 21 model–scene pairs, each with RGB, check-point and depth results, and
18 native meshes. Empty fields represent unavailable results, not zeros. 3DGS
has no native mesh in this comparison. The four 100K meshes were evaluated at
one sampling density. Mesh resource attribution is incomplete for SOF on 3K
and RaDe-GS on 100K; the geometry scores are included.

The CSV status refers to the **scoring track**, not the training attempt.
`NOT_RUN` means the product was not scored: on 20K, GSPrior stopped after a CUDA
illegal memory access and CityGS-X ran out of GPU memory during training.
CityGS-X was not trained on 100K. `NOT_RANKED` and `N/A_NO_FINAL_MODEL` also carry no score.
`N/A_NO_NATIVE_MESH` denotes a method without that output. Entries beginning
with `COMPLETE` or `ADOPTED` have scores; a `GAP` suffix flags resource attribution.
`ADOPTED_PILOT` entries are the single-density 100K mesh comparisons.

- [Point residuals](results/point_residuals.csv) and [annotated views](results/marked_views.csv): paired readings, in metres.
- [Rank correlations](results/rank_correlations.csv): common and pairwise method sets.
- [Source digests](results/sources.csv): 81 main results and 42 control results.
- [Evaluation code](uavgeo/): camera geometry, depth, surface and RGB metrics.
- [Adapters](code/gcp/): rendering interfaces and survey utilities.
- [Calibration and SfM utilities](code/colmap/): preparation tools; official
  scoring uses the fixed cameras and transforms.
- [Tests](tests/): coverage gates, sampling, alignment and numerical checks.
