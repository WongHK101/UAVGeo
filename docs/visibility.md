# Capturing visibility packets

The reference implementation is [readout.py](../uavgeo/readout.py).
Q50 is a weighted median of **camera-axis depths**. A primitive's weight is
the accumulated ray transmittance before that primitive times its opacity at
the pixel. Apply the renderer's visibility rules, cutoffs and early termination.
Sort by depth only after computing the weights. Select the first depth at
which the cumulative weight reaches at least half the **total** weight.
Keep signed contributions until after reduction.

## From a patched renderer

1. Apply the method's evaluation patches to the corresponding upstream revision.
   The existing standalone moment exporters alone do not generate Q50 packets.
   Run the instrumentation step on the patched rasterizer directory containing
   `cuda_rasterizer/` and `setup.py`. For example, for QGS:

   ```sh
   python patches/visibility/instrument.py qgs path/to/diff-quadratic-rasterization /tmp/uavgeo-qgs
   cd /tmp/uavgeo-qgs
   python setup.py build_ext --inplace
   ```

   Use a **new** target and the upstream CUDA/PyTorch environment. Load that
   instrumented extension before importing the renderer. Keep the UAVGeo root on
   the Python path. The tool checks hook sites in a copy, including the QGS
   sorted branch and SOF hierarchical branch. The SOF bridge traces the single
   (1, z, z²) moment pass, excluding RGB and inverse moments, and restores the
   rasterizer even on failure. For QGS both branches must read
   center z, not quadratic intersection depth or native mesh `surf_depth`.
2. Use the registered (camera, image) from `uavgeo.inputs.views`, the frozen
   model, and the matching upstream renderer in a single process. Pass the loaded
   `_C` module and a zero-argument callback rendering that view with
   `raw_metric_depth_accumulators` enabled. Do not convert camera units in
   the callback. The following is an integration example inside the adapter:

   ```python
   from uavgeo.capture import capture
   from uavgeo.readout import identity, write_manifest

   binding = identity("qgs", model_sha256, "position", 1.0)
   rows = []
   for i, name in enumerate(sorted(marks)):
       rows.append(capture(extension, lambda: render_one(name),
                           out / f"{i:06d}.npz", poses[name], binding,
                           marks=marks[name]))
   write_manifest(out / "depth_export_manifest.json", "3K", binding,
                  out / "conformance.json", rows)
   ```

   Here `marks[name]` is the list of (u, v) annotations for check points.
   For a separate `"depth"` export, iterate over exactly the held-out names,
   omit `marks` and keep the same model SHA-256. Bind each export to its own
   passing adapter report. Use `capacity` to bound captured layers per pixel;
   overflow is an error, not a truncation rule.

3. Check traced mass and first moment against the raw renderer outputs and
   independently check the camera convention, model identity and depth term.
   The JSON report must contain the fields returned by `identity` plus a
   top-level `status` of `PASS` for those checks; keep evidence with the report.
   The writer verifies the binding, not the scientific validity of the report.
   Use the [scoring commands](evaluation.md#survey-check-points).

## Portable data contract

The reader checks the image, dimensions, SHA-256 of the camera parameters
and pose, model SHA-256, scene release, depth term and file digest. Store
primitive-center z for 3DGS, PGSR, RaDe-GS, SOF, QGS and GSPrior; per-pixel
surfel z for 2DGS, CityGaussianV2 and MetroGS; local-plane z for CityGS-X.
For GSPrior supply the conversion from normalized z to SfM units once, in
`raw_z_to_sfm`. CityGS-X and GSPrior have result tables but no public
method-specific training assets or hooks here.

For an independent renderer, call `reduce_layers` with selected flattened
pixel indices, raw mass A and first moment M1 per pixel, and two pixel-by-layer
arrays (z and weight, zero padded). Use `selected_pixels` to build the index.
Then call `write_packet` and `write_manifest` as above.

- Position packets retain all four neighbors' contributions for subpixel pooling.
- Depth packets retain A, M1 and Q50 on the stride-four grid with origin (0, 0).
  The valid mask is derived from these fields at evaluation time.
- The same packet supports the explicit Mean control. Old v2 packets cannot
  produce Q50. Do not use historical intersection-based QGS products for either table.
