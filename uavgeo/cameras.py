"""UAVGeo: common camera model and world-to-camera convention."""

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Camera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass(frozen=True)
class Image:
    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str


CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def read_exact(handle: Any, n: int) -> bytes:
    data = handle.read(n)
    if len(data) != n:
        raise EOFError(f"expected {n} bytes, received {len(data)}")
    return data


def read_c_string(handle: Any) -> str:
    chunks: list[bytes] = []
    while True:
        value = read_exact(handle, 1)
        if value == b"\x00":
            return b"".join(chunks).decode("utf-8")
        chunks.append(value)


def read_colmap_model(model_dir: Path) -> tuple[dict[int, Camera], dict[str, Image]]:
    cameras: dict[int, Camera] = {}
    with (model_dir / "cameras.bin").open("rb") as handle:
        count = struct.unpack("<Q", read_exact(handle, 8))[0]
        for _ in range(count):
            camera_id, model_id, width, height = struct.unpack(
                "<iiQQ", read_exact(handle, 24)
            )
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"unsupported COLMAP camera model id: {model_id}")
            model, num_params = CAMERA_MODELS[model_id]
            params = np.asarray(
                struct.unpack(f"<{num_params}d", read_exact(handle, 8 * num_params)),
                dtype=np.float64,
            )
            cameras[camera_id] = Camera(camera_id, model, width, height, params)

    images: dict[str, Image] = {}
    with (model_dir / "images.bin").open("rb") as handle:
        count = struct.unpack("<Q", read_exact(handle, 8))[0]
        for _ in range(count):
            image_id = struct.unpack("<i", read_exact(handle, 4))[0]
            qvec = np.asarray(struct.unpack("<4d", read_exact(handle, 32)))
            tvec = np.asarray(struct.unpack("<3d", read_exact(handle, 24)))
            camera_id = struct.unpack("<i", read_exact(handle, 4))[0]
            name = read_c_string(handle)
            num_points = struct.unpack("<Q", read_exact(handle, 8))[0]
            handle.seek(24 * num_points, os.SEEK_CUR)
            if name in images or camera_id not in cameras:
                raise ValueError(f"Duplicate image or missing intrinsics: {name}")
            images[name] = Image(image_id, qvec, tvec, camera_id, name)

    if not cameras or not images:
        raise ValueError("empty COLMAP model")
    for camera in cameras.values():
        if camera.model != "PINHOLE":
            raise ValueError(
                f"UAVGeo expects an undistorted PINHOLE model, received {camera.model}"
            )
    return cameras, images


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.asarray(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )
