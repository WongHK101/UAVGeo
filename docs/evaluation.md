# UAVGeo evaluation guide

[Download the dataset](../README.md#dataset) and place its `data/` folder in the repository root.
Run the commands from the repository root after the [installation steps](../README.md#getting-started).
The three core scenes are `3K`, `20K` and `100K`. The camera and point checks
also cover `5K`, `10K` and `50K`.

## Input layout

The examples use 3K. Replace `data` with your local input root. Use the
scene ID in [scenes.json](../configs/scenes.json) for directory names.

```text
data/
  formal_inputs/gcp_3000_20260602/
    NATIVE_QUARTER_INPUT_MANIFEST.json
    train/{images/,sparse/0/}
    test/{images/,sparse/0/}
  protocol/
    observation_semantics.csv
    scenes/gcp_3000_20260602/common_sim3.json
  points.csv
  3K.laz
  predictions/                     <image stem>.png
  position/                        depth_export_manifest.json and packets
  heldout/                         depth_export_manifest.json and packets
  post.ply
```

Use the unmodified input manifests and camera binaries, the corrected derived
point table for `points.csv`, and the original scene LAZ file. Renaming the files
is fine; changing their bytes invalidates the checksums. The published
[RGB contract](../configs/rgb.json) binds all six image splits.
These are COLMAP PINHOLE images (1,414 × 1,024 or 1,025). A method may use a
normalized coordinate system internally but must convert depths back to the
shared COLMAP units before evaluation. For Graphdeco-style adapters, pass
`--resolution 1`; the input images are already at evaluation resolution.

```sh
python -m uavgeo check 3K --inputs data/formal_inputs --protocol data/protocol --points data/points.csv
```

This checks the split, camera records, transform and survey bindings, not every
image or LiDAR return. A valid 3K input reports 94 cameras, 12 held-out views,
147 annotations, five controls and four check points. Choose a fresh output
path for each scoring command.

## RGB

```sh
python -m uavgeo rgb 3K --inputs data/formal_inputs --predictions data/predictions --upstream third_party/gaussian-splatting --weights third_party/hub/checkpoints --output outputs/rgb.json
```

Use the [Gaussian Splatting implementation](https://github.com/graphdeco-inria/gaussian-splatting/tree/2eee0e26d2d5fd00ec462df47752223952f6bf4e)
and the matching PyTorch and torchvision versions in the RGB contract. The
`checkpoints` directory must already contain `vgg16-397923af.pth` and `vgg.pth`.
The evaluator checks source and weight digests, reports runtime differences,
and defaults to CPU. Use `--device cuda` for GPU inference.

Save every held-out prediction as a full-size RGB PNG with no exposure fitting.
For each frame the evaluator computes PSNR, SSIM and VGG LPIPS on sRGB values
in [0, 1], then averages each metric over views.

## Depth packets

The [adapters](../code/gcp/) work with the corresponding [patches](../patches/)
to the upstream projects. Patch names identify the upstream commit prefix and
the component (renderer, rasterizer or build dependency). Use the method's own
environment. The patches expose the accumulators used for evaluation; applying
them is not a training recipe. For CityGS-X and GSPrior, the release includes
the numerical results but no upstream source, method-specific patches or weights.

Use [visibility-v3 exports](visibility.md) for both depth-based products.
Each manifest binds the scene, camera coordinates, model, depth term, report
and packet hashes. The evaluator matches registered cameras by image name, not
the loader's split label. A moved report may be supplied via `--conformance PATH`.

Read camera-axis z in the original SfM units. The default Q50 sorts contributing
depths after compositing and picks the first at half the total visible mass.
For the paired Mean control append `--readout Mean` to either command and use
a separate output. Old moment packets can only be read explicitly as Mean
diagnostics: they do not encode the depth distribution.

### Survey check points

```sh
python -m uavgeo position 3K --inputs data/formal_inputs --protocol data/protocol --points data/points.csv --manifest data/position/depth_export_manifest.json --output outputs/position.json
```

Supply every annotated check-point view, including both training and held-out
images. At each zero-based annotation, multiply each neighboring pixel's layer
weights by its bilinear coefficient. Pool all four pixels, then take Q50.
All four neighbors must be inside the image. Require finite inputs, pooled
weight A > 10⁻⁶ and a positive finite result. Mean divides the pooled first
moment by A.

Use the view classes and azimuth bins in `observation_semantics.csv`. Views
within 5° of nadir are nadir views. In the SfM frame, measure azimuth from
the triangulated point to the camera center, from +y toward +x. The eight
45° bins are centered at 0°, 45°, …, 315°: bin 0 spans [−22.5°, 22.5°).

For each point, [coverage](../uavgeo/geometry.py) requires valid depths in
at least half of its annotated views, including two or more nadir and two or
more oblique views. At least two occupied oblique bins must have centers
separated by 90° or more on the circle. Take the geometric median within each
nonempty (view class, bin) group, then the geometric median across groups.
If any check point fails coverage, the model is unranked for that scene.

The shared Sim(3) maps the estimate to easting, northing (EPSG:4545) and
normal height. For residuals (ΔE, ΔN, ΔH) = estimated minus surveyed coordinates,
average over check points: `rmse_h_m` (hor) = √mean(ΔE² + ΔN²),
`rmse_z_m` (vert) = √mean(ΔH²) and `rmse_3d_m` = √mean(ΔE² + ΔN² + ΔH²).

### Depth-derived surfaces

```sh
python -m uavgeo depth 3K --inputs data/formal_inputs --protocol data/protocol --manifest data/heldout/depth_export_manifest.json --lidar data/3K.laz --output outputs/depth.json
```

Use exactly the test split for the chosen scene. Starting at pixel (0, 0), take
every fourth sample along each axis. Require finite A ≥ 0.5, positive finite
first moment and positive finite depth for the selected readout.
Back-project the samples, apply the scene alignment, transform horizontal
coordinates to UTM 49N and pool occupied voxels. No triangle mesh is built here.

For the 100K view comparison, export both splits from one 3DGS checkpoint
as visibility-v3 packets. Score the held-out split first:

```sh
python -m uavgeo depth 100K --inputs data/formal_inputs --protocol data/protocol --lidar data/100K.laz --manifest data/heldout/depth_export_manifest.json --readout Mean --output outputs/heldout_mean.json
python -m uavgeo depth 100K --inputs data/formal_inputs --protocol data/protocol --lidar data/100K.laz --manifest data/train/depth_export_manifest.json --readout Mean --train-sensitivity --heldout-result outputs/heldout_mean.json --output outputs/train_mean.json
```

The second command checks the method, checkpoint digest, readout and split
against the held-out result. Its output records that result's digest.
For the published pair, `python results/compare.py` reads the intersection
(`shared_xy_cells_20cm`) and checks `shared_over_training` in
[view_support.csv](../results/view_support.csv). The 314-view footprint covers 3,081,767 of the 3,172,847
horizontal 20 cm cells occupied with 2,196 views (97.13%). These 2D cells
describe overlap; they are not the grid used to score 3D geometry.

## Native mesh

```sh
python -m uavgeo mesh 3K --protocol data/protocol --mesh data/post.ply --lidar data/3K.laz --output outputs/mesh.json
```

Use the method's native postprocessed triangle mesh, not its Gaussian centres.
For a mesh still in normalized coordinates, pass `--normalization file.json`
with `original_colmap_units_per_normalized_unit` (scalar) and
`translate_original_colmap` (three numbers). The inverse is
`xyz_colmap = xyz_normalized * units_per_normalized_unit - translate_original_colmap`.

After alignment, clip triangles at the horizontal ROI boundary without capping
holes. Draw samples in proportion to clipped triangle area at 10,000 points/m²,
using seed 20260912. Sampling density is fixed independently of vertex density.

## Shared LiDAR scoring

The evaluator uses the original LAZ with EPSG:32649 horizontal coordinates.
For these surveys, the median normal-minus-ellipsoid height over 52 paired
records is **23.980370989262134 m**. Add it to LiDAR heights only. The
[point derivation utility](../uavgeo/derive_points.py) recomputes dependent
fields from survey coordinates and receiver parameters; it never overwrites
its input. Registration already puts reconstructed heights in the normal-height
system.

Use the same nadir-overlap rectangle, no vertical clipping and no ICP for both
tracks. Each occupied 5 cm voxel contributes its centre once. At threshold τ,
precision is the share of reconstruction centres within τ of LiDAR, and recall
is the share of LiDAR centres within τ of the reconstruction. Report their
harmonic mean at 5, 10 and 20 cm (comparison tolerance 10⁻⁹ m), setting the
F-score to zero if both are zero. CD (`chamfer_l1_mean_m`) is the arithmetic
mean of the two directed mean nearest-neighbor distances, computed with
unsquared Euclidean distances. All distances in the CSVs are in
metres. The full ROI reference is retained even where a reconstruction has
no samples.

The geometry reference environment used NumPy 2.3.2, SciPy 1.16.3, pyproj
3.7.2, Shapely 2.1.2, laspy 2.7.0 and trimesh 4.4.9. Large-scene scoring
requires sufficient memory for the voxel sets and nearest-neighbour indices.
