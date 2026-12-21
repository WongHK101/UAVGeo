"""Metric geometry on the common, unrefitted UAVGeo coordinate frame."""

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import box

VOXEL_M = 0.05
THRESHOLDS_M = (0.05, 0.10, 0.20)
THRESHOLD_EPSILON_M = 1e-9
VERTICAL_SHIFT_M = 23.980370989262134
VOXEL_PACK_BITS = 21
VOXEL_PACK_OFFSET = 1 << (VOXEL_PACK_BITS - 1)
VOXEL_PACK_LIMIT = 1 << VOXEL_PACK_BITS


def freeze_local_origin(roi: Any, voxel_m: float) -> np.ndarray:
    """Return a stable UTM-aligned origin shared by reference and reconstruction."""
    if not math.isfinite(voxel_m) or voxel_m <= 0:
        raise ValueError("voxel size must be finite and positive")
    return np.asarray(
        [
            math.floor(float(roi.bounds[0]) / voxel_m) * voxel_m,
            math.floor(float(roi.bounds[1]) / voxel_m) * voxel_m,
            0.0,
        ],
        dtype=np.float64,
    )


def voxel_batch_ids(
    points: np.ndarray, voxel_m: float, origin: np.ndarray
) -> np.ndarray:
    if points.size == 0:
        return np.empty(0, dtype=np.uint64)
    if points.dtype != np.float64 or origin.dtype != np.float64:
        raise TypeError("voxel assignment requires float64 points and origin")
    keys = np.floor((points - origin) / voxel_m).astype(np.int64) + VOXEL_PACK_OFFSET
    if np.any(keys < 0) or np.any(keys >= VOXEL_PACK_LIMIT):
        raise ValueError("voxel key exceeds the signed 21-bit packing range")
    packed = (
        (keys[:, 0].astype(np.uint64) << np.uint64(2 * VOXEL_PACK_BITS))
        | (keys[:, 1].astype(np.uint64) << np.uint64(VOXEL_PACK_BITS))
        | keys[:, 2].astype(np.uint64)
    )
    return np.unique(packed)


def voxel_centers_local(voxel_ids: np.ndarray, voxel_m: float) -> np.ndarray:
    """Decode packed voxel IDs as deterministic float64 centres in the local frame."""
    if voxel_ids.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    mask = np.uint64((1 << VOXEL_PACK_BITS) - 1)
    keys = np.column_stack(
        (
            (voxel_ids >> np.uint64(2 * VOXEL_PACK_BITS)) & mask,
            (voxel_ids >> np.uint64(VOXEL_PACK_BITS)) & mask,
            voxel_ids & mask,
        )
    ).astype(np.int64)
    keys -= VOXEL_PACK_OFFSET
    return (keys.astype(np.float64) + 0.5) * voxel_m


class ExactUnion:
    def __init__(self):
        self.levels = []

    def add(self, ids):
        carry = np.unique(np.asarray(ids, dtype=np.uint64))
        if not len(carry):
            return
        level = 0
        while level < len(self.levels) and self.levels[level] is not None:
            carry = np.union1d(self.levels[level], carry)
            self.levels[level] = None
            level += 1
        if level == len(self.levels):
            self.levels.append(carry)
        else:
            self.levels[level] = carry

    def finish(self):
        ids = np.empty(0, dtype=np.uint64)
        for block in self.levels:
            if block is not None:
                ids = np.union1d(ids, block)
        return ids


def query_distances(tree: cKDTree, points: np.ndarray, chunk: int) -> np.ndarray:
    if points.dtype != np.float64:
        raise TypeError("nearest-neighbour queries require float64 local coordinates")
    output = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), chunk):
        stop = min(start + chunk, len(points))
        distance, _ = tree.query(points[start:stop], k=1, workers=-1)
        output[start:stop] = distance
    return output


def summarize_distances(
    reconstruction: np.ndarray,
    reference: np.ndarray,
    thresholds_m: list[float],
    query_chunk: int,
    threshold_epsilon_m: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    reference_tree = cKDTree(reference)
    recon_to_ref = query_distances(reference_tree, reconstruction, query_chunk)
    del reference_tree
    reconstruction_tree = cKDTree(reconstruction)
    ref_to_recon = query_distances(reconstruction_tree, reference, query_chunk)
    del reconstruction_tree

    metrics: dict[str, Any] = {
        "reconstruction_points": int(len(reconstruction)),
        "reference_points": int(len(reference)),
        "accuracy_mean_m": float(np.mean(recon_to_ref)),
        "accuracy_median_m": float(np.median(recon_to_ref)),
        "accuracy_p95_m": float(np.quantile(recon_to_ref, 0.95)),
        "completeness_mean_m": float(np.mean(ref_to_recon)),
        "completeness_median_m": float(np.median(ref_to_recon)),
        "completeness_p95_m": float(np.quantile(ref_to_recon, 0.95)),
        "chamfer_l1_mean_m": float(
            0.5 * (np.mean(recon_to_ref) + np.mean(ref_to_recon))
        ),
        "symmetric_rmse_m": float(
            np.sqrt(0.5 * (np.mean(recon_to_ref**2) + np.mean(ref_to_recon**2)))
        ),
    }
    for threshold in thresholds_m:
        label = f"{int(round(threshold * 100))}cm"
        comparison_threshold = threshold + threshold_epsilon_m
        precision = float(np.mean(recon_to_ref <= comparison_threshold))
        recall = float(np.mean(ref_to_recon <= comparison_threshold))
        fscore = (
            0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
        metrics[f"precision_{label}"] = precision
        metrics[f"recall_{label}"] = recall
        metrics[f"fscore_{label}"] = fscore
    metrics["threshold_comparison_epsilon_m"] = threshold_epsilon_m
    return metrics, recon_to_ref, ref_to_recon


def frame(scene):
    from .inputs import SCENES

    roi = box(*SCENES[scene]["roi_m"])
    return roi, freeze_local_origin(roi, VOXEL_M)


def lidar_surface(chunks, roi, origin):
    """UAVGeo LiDAR only: UTM 49N and ellipsoid heights, all returns."""
    from shapely import contains_xy

    union = ExactUnion()
    for points in chunks:
        x, y, z = (
            np.asarray(c, dtype=np.float64) for c in (points.x, points.y, points.z)
        )
        keep = contains_xy(roi, x, y)
        xyz = np.column_stack((x[keep], y[keep], z[keep] + VERTICAL_SHIFT_M))
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid LiDAR return")
        union.add(voxel_batch_ids(xyz, VOXEL_M, origin))
    return voxel_centers_local(union.finish(), VOXEL_M)


def load_lidar(scene, path):
    import laspy
    from .inputs import SCENES, verified

    spec = SCENES[scene]
    if "lidar_sha256" not in spec:
        raise ValueError("Surface tables are defined on the three core scenes")
    verified(path, spec["lidar_sha256"])
    with laspy.open(path) as reader:
        crs = reader.header.parse_crs()
        if crs is None or crs.to_epsg() != 32649:
            raise ValueError("Expected UTM zone 49N (EPSG:32649)")
        return lidar_surface(reader.chunk_iterator(1_000_000), *frame(scene))


def score(surface, reference):
    for cloud in (surface, reference):
        if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) == 0:
            raise ValueError("Expected nonempty N x 3 voxel centres")
    metrics, _, _ = summarize_distances(
        surface, reference, THRESHOLDS_M, 250_000, THRESHOLD_EPSILON_M
    )
    return metrics
