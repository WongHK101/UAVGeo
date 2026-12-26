"""CPU regression checks on miniature arrays. No method or survey data required."""

import json

import numpy as np
import pytest
from shapely.geometry import box

from uavgeo import inputs, mesh, surface, depth
from uavgeo.cameras import Camera, Image
from uavgeo.derive_points import derive
from uavgeo.packets import derive_metric_depth_packet
from uavgeo.geometry import sha256_file

I = {
    "transform": {
        "scale": 1.0,
        "rotation": np.eye(3).tolist(),
        "translation": [0.0, 0.0, 0.0],
    }
}


def test_corrected_shift_and_coordinates():
    params = {
        "A0": -23.980484,
        "A1": 7.63696e-05,
        "A2": -4.53263e-05,
        "X0": 2564730.3055,
        "Y0": 528587.6295,
    }
    sample = {
        "cgcs2000_gk_cm108_e_m": "528635.374",
        "cgcs2000_gk_cm108_n_m": "2564764.247",
        "cgcs2000_normal_height_m": "108.927",
        "wgs84_ellipsoid_height_m": "1",
    }
    a, b = derive([sample, {**sample, "wgs84_ellipsoid_height_m": ""}], params)
    assert a["wgs84_ellipsoid_height_m"] == "84.94694401724807"
    assert b["wgs84_ellipsoid_height_m"] == ""
    assert surface.VERTICAL_SHIFT_M == 23.980370989262134


def test_distance_directions():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    ref = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [2.0, 0.0, 0.0]])
    metrics = surface.score(points, ref)
    assert metrics["precision_10cm"] == 0.5
    assert metrics["recall_10cm"] == 2 / 3
    assert metrics["fscore_10cm"] == pytest.approx(4 / 7)
    assert metrics["recall_5cm"] == 1 / 3
    with pytest.raises(ValueError):
        surface.score(np.empty((0, 3)), ref)


def test_roi_and_vertical_shift():
    from types import SimpleNamespace

    region = box(0, 0, 1, 1)
    points = SimpleNamespace(x=[0.0, 0.11, 0.11, 4.0], y=[0.1] * 4, z=[0, 0.1, 0.1, 0])
    xyz = surface.lidar_surface([points], region, np.zeros(3))
    np.testing.assert_allclose(xyz, [[0.125, 0.125, 24.075]])
    sim = {
        "transform": {
            **I["transform"],
            "translation": [528635.374, 2564764.247, 108.927],
        }
    }
    assert np.all(mesh.to_metric(np.zeros((3, 3)), sim)[:, 2] == 108.927)


def test_clipping_and_stream():
    triangles = np.array([[[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 2.0, 1.0]]])
    clipped = mesh.clip_triangles(triangles, np.array([0.0, 0.0, 1.0, 1.0]))
    assert mesh.triangle_areas(clipped).sum() == pytest.approx(1.0)
    one = np.concatenate(list(mesh.sample_batches(clipped, mesh.DENSITY, mesh.SEED)))
    two = np.concatenate(
        list(mesh.sample_batches(clipped, mesh.DENSITY, mesh.SEED, 333))
    )
    assert np.array_equal(one, two)
    assert one.shape == (10_000, 3)
    assert np.all((one[:, :2] >= 0) & (one[:, :2] <= 1))
    union = surface.ExactUnion()
    for part in np.array_split(two, 9):
        union.add(surface.voxel_batch_ids(part, 0.05, np.zeros(3)))
    assert np.array_equal(
        union.finish(), surface.voxel_batch_ids(one, 0.05, np.zeros(3))
    )


def packet(tmp_path):
    a = np.ones((8, 8), dtype=np.float32)
    a[::4, ::4] = np.array([[0.5, 0.49], [1.0, 0.0]])
    path = tmp_path / "packet.npz"
    np.savez(path, **derive_metric_depth_packet(a, a * 2, a * 4, a / 2))
    return {
        "packet_sha256": sha256_file(path),
        "packet_path": path.name,
        "image_name": "a.JPG",
        "width": 8,
        "height": 8,
    }


def test_depth_packet_identity(tmp_path):
    row = packet(tmp_path)
    cam = Camera(1, "PINHOLE", 8, 8, np.array([4.0, 4.0, 0.0, 0.0]))
    im = Image(1, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1, "a.JPG")
    from pyproj import Transformer

    sim = {"transform": {**I["transform"], "translation": [528635.0, 2564764.0, 0.0]}}
    x, y = Transformer.from_crs(4545, 32649, always_xy=True).transform(
        528635.0, 2564764.0
    )
    region = box(x - 5, y - 5, x + 5, y + 5)
    origin = surface.freeze_local_origin(region, 0.05)
    result = depth.depth_surface(
        tmp_path,
        {im.name: row},
        {im.name: (cam, im)},
        sim,
        region,
        origin,
        readout="Mean",
    )
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result[:, 2], 2.025)
    with pytest.raises(ValueError, match="digest"):
        inputs.load_packet(tmp_path, {**row, "packet_sha256": "0" * 64}, cam)


def test_eval_membership_not_loader_label(tmp_path):
    report = tmp_path / "report"
    report.write_text("ok")
    info = {
        "scene": inputs.SCENES["3K"]["id"],
        "primary_depth_tensor": "alpha_normalized_expected_camera_z",
        "primary_depth_semantics": "camera_z",
        "image_domain": inputs.RGB["input_binding"]["pixel_domain"],
        "source_data_release_root_digest_sha256": inputs.RGB["input_binding"][
            "release_root_digest_sha256"
        ],
        "pixel_coordinate_convention": "zero_based_pixel_centers",
        "camera_sets": "train",
        "camera_z_unit_contract": "frozen_colmap_model_camera_z_units",
        "adapter_conformance_status": "PASS",
        "adapter_conformance_report": report.name,
        "adapter_conformance_report_sha256": sha256_file(report),
        "numerical_support_floor": 1e-6,
        "depth_index": [packet(tmp_path)],
        "rendered_view_count": 1,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Q50"):
        inputs.packet_index("3K", path, {"a.JPG"})
    assert list(inputs.packet_index("3K", path, {"a.JPG"}, readout="Mean")) == ["a.JPG"]
    with pytest.raises(ValueError, match="names"):
        inputs.packet_index("3K", path, {"b.JPG"}, readout="Mean")
