"""Depth queries at the benchmark camera centres and annotated pixels."""

from collections import Counter, defaultdict

import numpy as np
from pyproj import Transformer
from shapely import contains_xy

from .cameras import qvec_to_rotmat
from .geometry import (
    aggregate_view_groups,
    coverage_gate,
    residual_statistics,
    sample_raw_moment_camera_z,
    scene_ranking_status,
    sim3_from_mapping,
)
from .inputs import load_packet
from .readout import at_mark, grid
from .surface import ExactUnion, VOXEL_M, voxel_batch_ids, voxel_centers_local


def depth_surface(root, index, poses, sim3, roi, origin, readout="Q50"):
    transform = sim3_from_mapping(sim3)
    scale, rotation, translation = (
        transform.scale,
        transform.rotation,
        transform.translation,
    )
    transformer = Transformer.from_crs(4545, 32649, always_xy=True)
    union = ExactUnion()
    pixel_stride, alpha_min, voxel_m = 4, 0.5, VOXEL_M
    for name, row in index.items():
        camera, image = poses[name]
        packet = load_packet(root, row, camera, image, readout=readout)
        if "A" in packet:
            depth, valid = grid(packet, readout)
            alpha = packet["A"]
        else:
            depth, alpha, valid = (
                packet[key][::pixel_stride, ::pixel_stride]
                for key in (
                    "alpha_normalized_expected_camera_z",
                    "accumulated_alpha",
                    "metric_depth_valid_mask",
                )
            )
        v = np.arange(0, camera.height, pixel_stride, dtype=np.float64)[:, None]
        u = np.arange(0, camera.width, pixel_stride, dtype=np.float64)[None, :]
        mask = valid & np.isfinite(depth) & (depth > 0) & (alpha >= alpha_min)
        if not np.any(mask):
            continue

        fx, fy, cx, cy = camera.params[:4]
        z = depth[mask].astype(np.float64)
        x_cam = ((np.broadcast_to(u, depth.shape)[mask] - cx) / fx) * z
        y_cam = ((np.broadcast_to(v, depth.shape)[mask] - cy) / fy) * z
        xyz_cam = np.column_stack((x_cam, y_cam, z))
        world = (xyz_cam - image.tvec) @ qvec_to_rotmat(image.qvec)
        target = scale * (world @ rotation.T) + translation
        e, n = transformer.transform(target[:, 0], target[:, 1])
        inside = contains_xy(roi, e, n)
        if np.any(inside):
            xyz = np.column_stack((e[inside], n[inside], target[inside, 2]))
            new_ids = voxel_batch_ids(xyz, voxel_m, origin)
            if new_ids.size:
                union.add(new_ids)

    return voxel_centers_local(union.finish(), VOXEL_M)


def position(root, index, poses, sim3, xyz, observations, readout="Q50"):
    transform = sim3_from_mapping(sim3)
    expected = set(sim3["checkpoint_points"])
    marked = [r for r in observations if r["active_role"] == "checkpoint"]
    counts = Counter(r["point_name"] for r in marked)
    if set(counts) != expected:
        raise ValueError("Check point roles differ from the alignment record")
    valid = defaultdict(list)
    by_image = defaultdict(list)
    for row in marked:
        by_image[row["image_name"]].append(row)
    for name, annotations in sorted(by_image.items()):
        camera, image = poses[name]
        packet = load_packet(
            root, index[name], camera, image, readout=readout, product="position"
        )
        fx, fy, cx, cy = camera.params
        for row in annotations:
            u, v = float(row["u_px"]), float(row["v_px"])
            if "A" in packet:
                z = at_mark(packet, u, v, camera.width, camera.height, readout)
                if z is None:
                    continue
            else:
                sample = sample_raw_moment_camera_z(
                    packet["accumulated_alpha"], packet["weighted_camera_z_sum"], u, v
                )
                if not sample["valid"]:
                    continue
                z = sample["camera_z"]
            ray = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])
            point = qvec_to_rotmat(image.qvec).T @ (ray - image.tvec)
            valid[row["point_name"]].append(
                {
                    "model_xyz": point,
                    "view_class": row["view_class"],
                    "azimuth_bin_45deg": int(row["azimuth_bin_45deg"]),
                }
            )

    residuals = {}
    failures = {}
    for point in sorted(expected):
        rows = valid[point]
        gate = coverage_gate(
            expected_observation_count=counts[point],
            valid_view_classes=[r["view_class"] for r in rows],
            valid_azimuth_bins_45deg=[r["azimuth_bin_45deg"] for r in rows],
        )
        if not gate["passed"]:
            failures[point] = gate["failure_reasons"]
            continue
        estimate, _ = aggregate_view_groups(rows)
        residuals[point] = (transform.apply(estimate) - xyz[point]).tolist()
    return {
        **scene_ranking_status(len(expected), len(residuals)),
        "residuals_enh_m": residuals,
        "failures": failures,
        "metrics": residual_statistics(residuals.values()) if not failures else None,
    }
