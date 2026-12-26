<h1 align="center"><img src="assets/mark.svg" width="41" height="41" align="absmiddle" alt=""> UAVGeo</h1>

<p align="center"><strong>Benchmarking Geometric Accuracy in UAV&nbsp;Gaussian&nbsp;Splatting</strong></p>

<p align="center">
  <a href="#dataset"><strong>Dataset</strong></a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Quick start</a>
</p>

[![Six evaluation regions and 46 surveyed points over the 100K reconstruction. The insets show target G13 in an aerial photograph, the LiDAR point cloud and a mesh from the same viewpoint.](assets/overview.jpg)](assets/overview.jpg)

<p align="center">
  <strong>6&nbsp;survey&nbsp;areas</strong>&nbsp; · &nbsp;<strong>6,187&nbsp;aerial&nbsp;images</strong>
  &emsp; <strong>46&nbsp;GNSS&nbsp;points</strong>&nbsp; · &nbsp;<strong>1,018&nbsp;image&nbsp;annotations</strong>
</p>

**Does better rendering imply more accurate positioning?** UAVGeo compares novel views with aerial photographs, 3D positions with GNSS measurements
and reconstructed surfaces with airborne LiDAR.

## Dataset

**[Download from Baidu Netdisk](https://pan.baidu.com/s/1HKhgqlhJM_2rDwUnPyY9lw)**

Request the access code (提取码) by email:<br>
<1047927843@qq.com> / <hhq@st.gxu.edu.cn>

The six partly overlapping surveys cover buildings, plazas, roads and vegetation.
Each combines nadir views with oblique images facing north, east, south and west.
The download includes photographs, COLMAP cameras and poses, surveyed coordinates,
image annotations and LiDAR point clouds.

| Scene | Area (m²) | Train / test | Control / check |
|---|---:|---:|---:|
| **3K** | 3,709 | 82 / 12 | 5 / 4 |
| 5K | 6,065 | 88 / 13 | 6 / 4 |
| 10K | 8,457 | 854 / 122 | 6 / 4 |
| **20K** | 21,736 | 260 / 38 | 5 / 4 |
| 50K | 58,225 | 1,932 / 276 | 12 / 11 |
| **100K** | 126,844 | 2,196 / 314 | 11 / 10 |

*Areas refer to the evaluation regions. We compare ten methods across 3K, 20K and 100K.*

<details>
<summary>Survey points and camera splits</summary>

[![Control and check points relative to the evaluation region and LiDAR coverage on 3K, 20K and 100K.](assets/survey-points.png)](assets/survey-points.png)

Each target is marked in 8–18 images per scene. Because the surveys overlap, the same
point can be a control in one scene and a check point in another. The map above shows
these roles; the opening overview distinguishes the two static GNSS stations from the
44 RTK densification points.

All 6,187 images contribute to structure from motion. We use 5,412 to train the
reconstructions and reserve 775 for testing.

[Scene definitions](configs/scenes.json) · [Camera splits](configs/rgb.json) · [Data layout](docs/evaluation.md#input-layout)

</details>

## Evaluation

[![A held-out image and a PGSR rendering, a surveyed target and its back-projection, and two surface products evaluated against LiDAR.](assets/protocol.png)](assets/protocol.png)

We fit **one alignment per scene** using ground control points and apply it to every
method. We withhold the check points from this fit. For each one, we back-project
depths at the marks in multiple images and compare the recovered 3D coordinates
with the GNSS measurements.

| Track | Input | Scores |
|:---|:---|:---|
| [Novel views](results/rgb.csv) | Full frames at held-out camera poses | PSNR ↑ · SSIM ↑ · LPIPS ↓ |
| [Position](results/checkpoints.csv) | Targets marked in training and test views | Horizontal, vertical and 3D RMSE ↓ |
| [Depth](results/heldout_depth.csv) | Depths sampled from the same held-out views | F@10 cm ↑ · distances ↓ |
| [Mesh](results/native_mesh.csv) | Each method’s native triangle mesh | F@10 cm ↑ · distances ↓ |

Both surface tracks use the same LiDAR reference, evaluation region and 5 cm voxel
grid, with no further alignment. **Q50**, the visibility-weighted median depth,
is the default for check points and depth-derived surfaces.

<details>
<summary>How does Q50 compare with weighted mean depth?</summary>

We sort contributions by camera-axis depth and select the first depth at which
the cumulative weight reaches half the total. For a subpixel mark, we pool
contributions from the four neighboring pixels using bilinear weights before
taking the median. Both readouts use primitive-center depth for QGS, including on 3K.

Compared with [weighted mean depth](results/mean_control.csv), Q50 reduced 3D
check-point RMSE in 16 of 21 method–scene pairs and increased surface F@10 cm
in all 21, with a median gain of 9.74 percentage points.

[Depth packets](docs/visibility.md) · [Renderer patches](patches/) · [Survey scoring](docs/evaluation.md#survey-check-points)

</details>

<details>
<summary>Why sample depth from held-out views?</summary>

Held-out views test geometry from the same viewpoints as novel-view rendering.
All methods use the same cameras within a scene. The mesh track instead evaluates
each method’s own output, including training-view fusion or field extraction.

With Mean fixed, sampling the same 100K 3DGS model from 2,196 training views instead
of 314 held-out views raised recall at 10 cm from 20.58% to 61.18%. Precision
changed from 12.77% to 12.85%. This [view-support comparison](results/view_support.csv)
changes both the number and placement of cameras. The two footprints share
3,081,767 horizontal 20 cm cells, or 97.13% of the
training footprint. The [evaluation guide](docs/evaluation.md#depth-derived-surfaces)
explains how to pair the two runs.

</details>

## Results

### Image quality and positioning

[![Matched crops of held-out photographs and renderings from 3DGS, PGSR, RaDe-GS and MetroGS on 3K, 20K and 100K. Orange boxes show the crop locations.](assets/renderings.jpg)](assets/renderings.jpg)

**In all three scenes, PGSR achieved the lowest 3D check-point RMSE while other methods led in PSNR.** On 20K, MetroGS had the highest PSNR, but its
3D RMSE was 9.43 cm compared with 6.50 cm for PGSR.

| Scene | Methods | Best [PSNR](results/rgb.csv) (dB) ↑ | Best [3D RMSE](results/checkpoints.csv) (cm) ↓ |
|:---|---:|:---|:---|
| 3K | 10 | 2DGS (25.525) | PGSR (1.88) |
| 20K | 6 | MetroGS (22.070) | PGSR (6.50) |
| 100K | 5 | 3DGS (23.556) | PGSR (14.64) |

### Depth-derived surfaces and native meshes

[![Matched LiDAR and mesh views of two sites in each scene. The first column locates sites A and B; the other columns compare LiDAR with PGSR, RaDe-GS and MetroGS.](assets/surfaces.jpg)](assets/surfaces.jpg)

*Compare the roadside sign (3K, B), the facade (20K, A) and the tree crown (20K, B).*

**Different methods led on depth-derived surfaces and meshes in 3K and 100K.** The table
shows the best F-score at 10 cm within each track, using only methods with both
outputs. The four 100K meshes were evaluated at one sampling density.

| Scene | Paired | Best [depth F@10 cm](results/heldout_depth.csv) ↑ | Best [mesh F@10 cm](results/native_mesh.csv) ↑ |
|:---|---:|:---|:---|
| 3K | 9 | CityGS-X (0.9474) | RaDe-GS (0.9648) |
| 20K | 5 | MetroGS (0.4678) | MetroGS (0.4899) |
| 100K | 4 | RaDe-GS (0.3642) | PGSR (0.3051) |

[All results](results/) · [Point residuals](results/point_residuals.csv) · [Annotated views](results/marked_views.csv) · [Rank correlations](results/rank_correlations.csv)

<details>
<summary>Coverage, score status and source records</summary>

Across ten methods, 21 method–scene pairs have image, position and depth results.
Of these, 18 also have native meshes. 3DGS has no native mesh in this comparison.
Mesh resource attribution is incomplete for SOF on 3K and RaDe-GS on 100K;
both geometry scores are included.

The CSV status refers to the **scoring track**, not the training attempt.
`NOT_RUN` means the product was not scored: on 20K, GSPrior stopped after a CUDA
illegal memory access and CityGS-X ran out of GPU memory during training.
CityGS-X was not trained on 100K. `NOT_RANKED` and `N/A_NO_FINAL_MODEL` also carry no score.
`N/A_NO_NATIVE_MESH` denotes a method without that output. Entries beginning
with `COMPLETE` or `ADOPTED` have scores; a `GAP` suffix flags resource attribution.
`ADOPTED_PILOT` entries are the single-density 100K mesh comparisons.

Empty entries denote missing results, not zeros. [Source records](results/sources.csv)
cover 81 main results and 42 paired controls.

</details>

## Getting started

**Compare the results.** Reproduce the paired surface rankings and the Q50 comparison
with Python’s standard library. No downloads beyond this repository are needed.

```sh
git clone https://github.com/WongHK101/UAVGeo.git
cd UAVGeo
python results/compare.py
```

**Install the evaluators.** In a fresh Python 3.10–3.13 environment, install the
dependencies and run the CPU checks:

```sh
python -m pip install -r requirements.txt pytest
python -m uavgeo --help
python -m pytest -q
python code/gcp/check_packets.py
```

**Check a scene.** Copy the [dataset](#dataset) folder `data/` to the repository root
using the [input layout](docs/evaluation.md#input-layout). For 3K, this command checks
the camera split, alignment and survey records:

```sh
python -m uavgeo check 3K \
  --inputs data/formal_inputs \
  --protocol data/protocol \
  --points data/points.csv
```

The [evaluation guide](docs/evaluation.md) lists the required model outputs,
coordinate conventions and extra dependencies for RGB scoring. Model checkpoints,
depth packets and third-party weights are separate inputs.

[Evaluation code](uavgeo/) · [Adapters](code/gcp/) · [Calibration and SfM](code/colmap/) · [Renderer patches](patches/) · [Tests](tests/)
