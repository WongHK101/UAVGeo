"""UAVGeo visibility packets. Camera-axis z, not ray length or native fusion depth."""

import math
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .geometry import sha256_file

SCHEMA = "uavgeo_visibility_v3"
TERMS = {
    **dict.fromkeys(
        ("3dgs_original", "pgsr", "rade_gs", "sof", "qgs", "gsprior"), "center_z"
    ),
    **dict.fromkeys(("2dgs", "citygaussian_v2", "metrogs"), "surfel_z"),
    "citygs_x": "plane_z",
}
CONTRACT = {
    "packet_schema": SCHEMA,
    "primary_depth_tensor": "q50_camera_z",
    "visibility_weight": "transmittance_times_alpha",
    "quantile": "first_at_half_total_mass",
}


def camera_digest(pose):
    camera, image = pose
    vector = [camera.width, camera.height, *camera.params, *image.qvec, *image.tvec]
    return hashlib.sha256(np.asarray(vector, dtype="<f8").tobytes()).hexdigest()


def identity(method, model_sha256, product, scale):
    if method not in TERMS or product not in ("position", "depth"):
        raise ValueError("Unknown method or product")
    if not re.fullmatch("[0-9a-f]{64}", model_sha256):
        raise ValueError("Missing model SHA-256")
    if not math.isfinite(scale) or scale <= 0 or (method != "gsprior" and scale != 1):
        raise ValueError("Invalid camera-z unit conversion")
    return dict(
        **CONTRACT,
        method_id=method,
        model_sha256=model_sha256,
        product=product,
        depth_term=TERMS[method],
        raw_z_to_sfm=scale
    )


def weighted_median(z, weight):
    """Reduce the last axis. Weights already reflect the renderer's visibility order."""
    z, weight = np.asarray(z, np.float64), np.asarray(weight, np.float64)
    if z.shape != weight.shape or not z.ndim:
        raise ValueError("Expected matched layers")
    if not np.isfinite(z).all() or not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError("Invalid visible contribution")
    if not z.shape[-1]:
        return np.full(z.shape[:-1], np.nan)
    order = np.argsort(z, axis=-1, kind="stable")
    cum = np.cumsum(np.take_along_axis(weight, order, -1), axis=-1)
    total = cum[..., -1:]
    crossing = (cum >= total * 0.5).argmax(axis=-1, keepdims=True)
    pick = np.take_along_axis(order, crossing, -1)
    return np.where(total > 0, np.take_along_axis(z, pick, -1), np.nan)[..., 0]


def neighbors(u, v, width, height):
    if not (0 <= u < width - 1 and 0 <= v < height - 1):
        return None
    x, y = int(u), int(v)
    a, b = u - x, v - y
    start = y * width + x
    return (
        start + np.array([0, 1, width, width + 1]),
        np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]),
    )


def selected_pixels(width, height, marks=None):
    if marks is None:
        return (
            np.arange(0, height, 4)[:, None] * width + np.arange(0, width, 4)
        ).ravel()
    rows = [neighbors(u, v, width, height) for u, v in marks]
    return np.unique(
        np.concatenate([np.empty(0, dtype=int)] + [r[0] for r in rows if r])
    )


def at_mark(data, u, v, width, height, readout="Q50"):
    pair = neighbors(u, v, width, height)
    if pair is None:
        return None
    pix, coeff = pair
    ids = data["pixels"]
    loc = np.searchsorted(ids, pix)
    if np.any(loc >= len(ids)) or not np.array_equal(ids[loc], pix):
        raise ValueError("Missing annotation neighbors")
    if readout == "Q50":
        weights = data["weight"][loc] * coeff[:, None]
        if weights.sum() <= 1e-6:
            return None
        value = float(weighted_median(data["z"][loc].ravel(), weights.ravel()))
    elif readout == "Mean":
        mass = data["A"][loc] @ coeff
        if mass <= 1e-6:
            return None
        value = float((data["M1"][loc] @ coeff) / mass)
    else:
        raise ValueError("Unknown depth readout")
    return value if math.isfinite(value) and value > 0 else None


def grid(data, readout="Q50"):
    a, m1 = data["A"], data["M1"]
    valid = np.isfinite(a) & np.isfinite(m1) & (a >= 0.5) & (m1 > 0)
    if readout == "Mean":
        return np.divide(m1, a, out=np.zeros_like(m1, dtype=float), where=valid), valid
    if readout != "Q50":
        raise ValueError("Unknown depth readout")
    z = data["q50_camera_z"]
    return z, valid & np.isfinite(z) & (z > 0)


def check_layers(z, weight, a, m1):
    if z.ndim != 2 or z.shape != weight.shape or len(z) != len(a):
        raise ValueError("Layer dimensions")
    if not np.isfinite(z).all() or not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError("Invalid layers")
    if not np.allclose(weight.sum(1), a, rtol=5e-5, atol=1e-8):
        raise ValueError("Layer mass differs from renderer")
    if not np.allclose((z * weight).sum(1), m1, rtol=5e-5, atol=1e-7):
        raise ValueError("First moment differs from renderer")


def reduce_layers(binding, width, height, pixels, a, m1, z, weight):
    """Convert units once. Keep four-neighbor layers sparse, reduce dense views in blocks."""
    ids = np.asarray(pixels)
    scale = binding["raw_z_to_sfm"]
    a, m1 = np.asarray(a, float), np.asarray(m1, float) * scale
    if a.shape != ids.shape or m1.shape != ids.shape or ids.ndim != 1:
        raise ValueError("Pixel dimensions")
    if z.shape != weight.shape or len(z) != len(ids) or z.ndim != 2:
        raise ValueError("Layer dimensions")
    if binding["product"] == "position":
        z, weight = np.asarray(z, float) * scale, np.asarray(weight, float)
        check_layers(z, weight, a, m1)
        return dict(pixels=ids, A=a, M1=m1, z=z, weight=weight)
    if not np.array_equal(ids, selected_pixels(width, height)):
        raise ValueError("Expected the full stride-four grid")
    q = np.zeros(len(ids))
    for start in range(0, len(q), 2048):
        sl = slice(start, start + 2048)
        zz, ww = np.asarray(z[sl], float) * scale, np.asarray(weight[sl], float)
        check_layers(zz, ww, a[sl], m1[sl])
        q[sl] = weighted_median(zz, ww)
    shape = ((height + 3) // 4, (width + 3) // 4)
    return dict(A=a.reshape(shape), M1=m1.reshape(shape), q50_camera_z=q.reshape(shape))


def validate(data, product, width, height):
    if product == "depth":
        shape = ((height + 3) // 4, (width + 3) // 4)
        names = ("A", "M1", "q50_camera_z")
        if any(data[k].shape != shape for k in names):
            raise ValueError("Unexpected stride-four grid")
        supported = (data["A"] >= 0.5) & (data["M1"] > 0)
        if not np.isfinite(data["q50_camera_z"][supported]).all():
            raise ValueError("Missing Q50 on supported pixels")
    else:
        pixels = data["pixels"]
        if (
            pixels.ndim != 1
            or pixels.dtype.kind not in "iu"
            or np.any(pixels[1:] <= pixels[:-1])
            or np.any(pixels < 0)
            or np.any(pixels >= width * height)
            or not (pixels.shape == data["A"].shape == data["M1"].shape)
        ):
            raise ValueError("Invalid pixel index")
        check_layers(data["z"], data["weight"], data["A"], data["M1"])
    if not np.isfinite(data["A"]).all() or not np.isfinite(data["M1"]).all():
        raise ValueError("Nonfinite moments")
    if np.any(data["A"] < 0) or np.any(data["A"] > 1.0001):
        raise ValueError("Invalid mass")


def write_packet(path, binding, pose, data):
    camera, image = pose
    path = Path(path)
    validate(data, binding["product"], camera.width, camera.height)
    meta = dict(
        **binding,
        image_name=image.name,
        width=int(camera.width),
        height=int(camera.height),
        camera_sha256=camera_digest(pose)
    )
    with path.open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), **data)
    return dict(**meta, packet_path=path.name, packet_sha256=sha256_file(path))


def read_packet(path, row, pose):
    camera, image = pose
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"]))
        data = {k: npz[k] for k in npz.files if k != "meta"}
    binding = identity(
        row["method_id"], row["model_sha256"], row["product"], row["raw_z_to_sfm"]
    )
    expected = dict(
        **binding,
        image_name=image.name,
        width=int(camera.width),
        height=int(camera.height),
        camera_sha256=camera_digest(pose)
    )
    if meta != expected or any(row[k] != v for k, v in expected.items()):
        raise ValueError("Visibility packet does not match model or camera")
    validate(data, row["product"], camera.width, camera.height)
    return data


def check_report(report, binding):
    outcome = json.loads(report.read_text(encoding="utf-8"))
    if outcome.get("status") != "PASS" or any(
        outcome.get(k) != v for k, v in binding.items()
    ):
        raise ValueError(
            "Require a passing adapter report for this model and depth contract"
        )
    return outcome["status"]


def write_manifest(path, scene, binding, report, rows):
    from .inputs import RGB, SCENES

    path, report = Path(path), Path(report)
    if report.resolve().parent != path.resolve().parent:
        raise ValueError("Place the conformance report next to the manifest")
    if not rows or any(r[k] != v for r in rows for k, v in binding.items()):
        raise ValueError("Inconsistent packet bindings")
    doc = dict(
        **binding,
        scene=SCENES[scene]["id"],
        primary_depth_semantics="camera_z",
        pixel_coordinate_convention="zero_based_pixel_centers",
        image_domain=RGB["input_binding"]["pixel_domain"],
        source_data_release_root_digest_sha256=RGB["input_binding"][
            "release_root_digest_sha256"
        ],
        camera_z_unit_contract="frozen_colmap_model_camera_z_units",
        adapter_conformance_status=check_report(report, binding),
        adapter_conformance_report=report.name,
        adapter_conformance_report_sha256=sha256_file(report),
        numerical_support_floor=1e-6,
        rendered_view_count=len(rows),
        depth_index=rows
    )
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
