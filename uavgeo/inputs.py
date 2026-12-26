"""Bind the public scoring commands to immutable scene inputs."""

import csv
import json
from pathlib import Path

import numpy as np

from .cameras import read_colmap_model
from .geometry import sha256_file, sim3_from_mapping

CONFIG = Path(__file__).resolve().parents[1] / "configs"
PROTOCOL = json.loads((CONFIG / "scenes.json").read_text(encoding="utf-8"))
SCENES = PROTOCOL["scenes"]
RGB = json.loads((CONFIG / "rgb.json").read_text(encoding="utf-8"))


def verified(path, sha):
    if sha256_file(path) != sha:
        raise ValueError(f"Unexpected input digest: {path}")
    return path


def read_csv(path, sha):
    with verified(path, sha).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def view_manifest(scene, inputs):
    key = SCENES[scene]["id"]
    path = inputs / key / "NATIVE_QUARTER_INPUT_MANIFEST.json"
    binding = RGB["input_binding"]["scene_bindings"][key]
    verified(path, binding["formal_input_manifest_file_sha256"])
    doc = json.loads(path.read_text(encoding="utf-8"))
    if (
        doc["scene"] != key
        or doc["manifest_sha256"] != binding["formal_input_manifest_canonical_sha256"]
    ):
        raise ValueError("Wrong scene or split")
    return doc


def views(scene, inputs):
    doc = view_manifest(scene, inputs)
    rows = {r["image_name"]: r for r in doc["images"]}
    poses = {}
    for role in doc["roles"]:
        root = inputs / doc["scene"] / role["root"] / "sparse" / "0"
        for part in ("cameras", "images"):
            verified(root / (part + ".bin"), role[part + "_bin_sha256"])
        cameras, images = read_colmap_model(root)
        expected = {n for n, r in rows.items() if r["role"] == role["role"]}
        if set(images) != expected:
            raise ValueError("Camera names differ from the fixed split")
        for name, image in images.items():
            camera = cameras[image.camera_id]
            if (camera.width, camera.height) != (
                rows[name]["width"],
                rows[name]["height"],
            ):
                raise ValueError(f"Camera resolution mismatch for {name}")
            poses[name] = camera, image
    if set(poses) != set(rows):
        raise ValueError("Missing camera model")
    return rows, poses


def alignment(scene, protocol):
    spec = SCENES[scene]
    path = protocol / "scenes" / spec["id"] / "common_sim3.json"
    verified(path, spec["sim3_sha256"])
    doc = json.loads(path.read_text(encoding="utf-8"))
    sim3_from_mapping(doc)
    if set(doc["control_points"]) & set(doc["checkpoint_points"]):
        raise ValueError("A check point cannot be used to fit the scene transform")
    return doc


def targets(scene, protocol, points):
    rows = read_csv(points, PROTOCOL["targets_sha256"])
    xyz = {
        r["point_name"]: np.array(
            [
                r["cgcs2000_gk_cm108_e_m"],
                r["cgcs2000_gk_cm108_n_m"],
                r["cgcs2000_normal_height_m"],
            ],
            dtype=np.float64,
        )
        for r in rows
    }
    obs = read_csv(
        protocol / "observation_semantics.csv", PROTOCOL["observations_sha256"]
    )
    obs = [
        r
        for r in obs
        if r["scene"] == SCENES[scene]["id"]
        and r["active_formal_eligible"].lower() == "true"
    ]
    return xyz, sorted(obs, key=lambda r: (r["point_name"], r["image_name"]))


def packet_index(
    scene,
    path,
    expected,
    conformance=None,
    exact=True,
    *,
    readout="Q50",
    product="depth",
):
    """Validate the actual image names, not a renderer-specific split label."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    from .readout import SCHEMA, check_report, identity
    from .packets import METRIC_PACKET_SCHEMA

    if readout not in ("Q50", "Mean"):
        raise ValueError("Unknown depth readout")
    if doc.get("packet_schema") == SCHEMA:
        binding = identity(
            doc["method_id"], doc["model_sha256"], product, doc["raw_z_to_sfm"]
        )
    elif readout == "Mean" and doc.get("packet_schema") in (None, METRIC_PACKET_SCHEMA):
        binding = None  # Archived moments: unpaired diagnostics only.
    else:
        raise ValueError(
            "Q50 needs visibility-v3 packets; old moments support only --readout Mean"
        )
    checks = {
        **(binding or {"primary_depth_tensor": "alpha_normalized_expected_camera_z"}),
        "scene": SCENES[scene]["id"],
        "primary_depth_semantics": "camera_z",
        "pixel_coordinate_convention": "zero_based_pixel_centers",
        "image_domain": RGB["input_binding"]["pixel_domain"],
        "source_data_release_root_digest_sha256": RGB["input_binding"][
            "release_root_digest_sha256"
        ],
        "camera_z_unit_contract": "frozen_colmap_model_camera_z_units",
        "adapter_conformance_status": "PASS",
        "numerical_support_floor": 1e-6,
    }
    for field, value in checks.items():
        if doc.get(field) != value:
            raise ValueError(f"Depth manifest mismatch: {field}")
    report = conformance or path.parent / doc["adapter_conformance_report"]
    verified(report, doc["adapter_conformance_report_sha256"])
    items = doc["depth_index"]
    if binding:
        check_report(report, binding)
        if any(r.get(k) != v for r in items for k, v in binding.items()):
            raise ValueError("Mixed methods, models or depth terms in index")
    elif any(r.get("packet_schema") not in (None, METRIC_PACKET_SCHEMA) for r in items):
        raise ValueError("Mixed packet versions")
    by_name = {r["image_name"]: r for r in items}
    if len(items) != len(by_name) or len(items) != doc["rendered_view_count"]:
        raise ValueError("Invalid depth index or repeated image")
    if (exact and set(by_name) != set(expected)) or not set(expected).issubset(by_name):
        raise ValueError("Depth packet names differ from the required image set")
    return by_name


def load_packet(root, row, camera, image=None, *, readout="Q50", product="depth"):
    from .packets import METRIC_PACKET_SCHEMA, validate_metric_packet_npz

    path = root / Path(row["packet_path"]).name
    if path.resolve().parent != root.resolve():
        raise ValueError("Packet outside the packet directory")
    verified(path, row["packet_sha256"])
    if (row["width"], row["height"]) != (camera.width, camera.height):
        raise ValueError("Depth packet resolution differs from the registered view")
    from .readout import SCHEMA, read_packet

    if row.get("packet_schema") == SCHEMA:
        if row["product"] != product or image is None:
            raise ValueError("Packet product or camera mismatch")
        return read_packet(path, row, (camera, image))
    if readout != "Mean" or row.get("packet_schema") not in (
        None,
        METRIC_PACKET_SCHEMA,
    ):
        raise ValueError("Q50 cannot be derived from moments")
    return validate_metric_packet_npz(path, row)
