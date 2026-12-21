"""Full-frame sRGB evaluation with the upstream Gaussian Splatting metrics."""

import importlib.metadata
import math
from pathlib import Path
import platform
import sys
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .inputs import RGB, verified, view_manifest
from .geometry import sha256_file


def arithmetic_mean(values: Iterable[float]) -> float:
    items = [float(value) for value in values]
    if not items:
        raise ValueError("mean requires at least one value")
    if any(math.isinf(value) and value > 0 for value in items):
        return math.inf
    if not all(math.isfinite(value) for value in items):
        raise ValueError("mean contains a non-finite value")
    return math.fsum(items) / len(items)


def validate_metric_reference(
    *,
    contract: dict[str, Any],
    metric_reference_root: Path,
    vgg16_weights: Path,
    lpips_vgg_weights: Path,
) -> dict[str, Any]:
    metric_reference_root = metric_reference_root.expanduser().resolve()
    expected_files = contract["metric_reference"]["files_sha256"]
    files: dict[str, dict[str, Any]] = {}
    for relative, expected_sha in expected_files.items():
        path = metric_reference_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected_sha:
            raise ValueError(f"metric reference SHA mismatch for {relative}: {actual}")
        files[relative] = {"path": str(path), "sha256": actual}
    expected_weights = contract["metric_reference"]["weights_sha256"]
    weight_paths = {
        "vgg16-397923af.pth": vgg16_weights.expanduser().resolve(),
        "vgg.pth": lpips_vgg_weights.expanduser().resolve(),
    }
    weights: dict[str, dict[str, Any]] = {}
    for name, path in weight_paths.items():
        if path.name != name:
            raise ValueError(f"metric weight filename mismatch for {name}: {path.name}")
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected_weights[name]:
            raise ValueError(f"metric weight SHA mismatch for {name}: {actual}")
        weights[name] = {"path": str(path), "sha256": actual}
    if weight_paths["vgg16-397923af.pth"].parent != weight_paths["vgg.pth"].parent:
        raise ValueError(
            "metric weights must share the pinned torch-hub checkpoints directory"
        )
    return {
        "metric_reference_root": str(metric_reference_root),
        "files": files,
        "weights": weights,
    }


def _image_tensor(path: Path, torch: Any, device: str) -> Any:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return tensor.to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)


def _json_metric(value: float) -> float | str:
    if math.isinf(value) and value > 0:
        return "Infinity"
    if not math.isfinite(value):
        raise ValueError(f"unsupported non-finite metric: {value}")
    return float(value)


def compute_metrics(
    *,
    rows: list[dict[str, Any]],
    contract: dict[str, Any],
    metric_reference_root: Path,
    vgg16_weights: Path,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch  # noqa: WPS433
    import torchvision  # noqa: WPS433

    expected_runtime = contract["metric_reference"]["runtime"]
    actual_runtime = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "Pillow": importlib.metadata.version("Pillow"),
        "numpy": importlib.metadata.version("numpy"),
    }
    runtime_match = actual_runtime == expected_runtime
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA metric device requested but unavailable")

    # Both pinned files live in <torch-hub-dir>/checkpoints.  Point torch.hub
    # at the parent so torchvision and load_state_dict_from_url resolve those
    # exact verified cache entries without a network fetch.
    torch.hub.set_dir(str(vgg16_weights.expanduser().resolve().parent.parent))
    sys.path.insert(0, str(metric_reference_root.expanduser().resolve()))
    from lpipsPyTorch.modules.lpips import LPIPS  # noqa: WPS433
    from utils.image_utils import psnr  # noqa: WPS433
    from utils.loss_utils import ssim  # noqa: WPS433

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    criterion = LPIPS("vgg", "0.1").eval().to(device)

    output: list[dict[str, Any]] = []
    with torch.no_grad():
        for row in rows:
            prediction = _image_tensor(Path(row["prediction_path"]), torch, device)
            ground_truth = _image_tensor(Path(row["ground_truth_path"]), torch, device)
            if tuple(prediction.shape) != tuple(ground_truth.shape):
                raise ValueError(f"tensor shape mismatch for {row['image_name']}")
            psnr_value = float(psnr(prediction, ground_truth).mean().item())
            ssim_value = float(ssim(prediction, ground_truth).item())
            lpips_value = float(criterion(prediction, ground_truth).item())
            if not math.isfinite(ssim_value) or not math.isfinite(lpips_value):
                raise ValueError(f"non-finite SSIM/LPIPS for {row['image_name']}")
            output.append(
                {
                    **row,
                    "PSNR": _json_metric(psnr_value),
                    "SSIM": ssim_value,
                    "LPIPS_VGG": lpips_value,
                    "psnr_is_positive_infinity": math.isinf(psnr_value)
                    and psnr_value > 0,
                }
            )
            del prediction, ground_truth
    numeric_psnr = [
        math.inf if row["PSNR"] == "Infinity" else float(row["PSNR"]) for row in output
    ]
    means = {
        "PSNR": _json_metric(arithmetic_mean(numeric_psnr)),
        "SSIM": arithmetic_mean(float(row["SSIM"]) for row in output),
        "LPIPS_VGG": arithmetic_mean(float(row["LPIPS_VGG"]) for row in output),
    }
    runtime = {
        **actual_runtime,
        "matches_paper_runtime": runtime_match,
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0)
        if device.startswith("cuda")
        else None,
        "deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }
    return output, {"mean": means, "runtime": runtime}


def score_rgb(scene, inputs, predictions, upstream, weights, device):
    doc = view_manifest(scene, inputs)
    rows = []
    for item in doc["images"]:
        if item["role"] != "test":
            continue
        name = item["image_name"]
        pred = predictions / (Path(name).stem + ".png")
        gt = inputs / doc["scene"] / item["relative_path"]
        verified(gt, item["jpeg_sha256"])
        with Image.open(pred) as p, Image.open(gt) as t:
            if (
                p.mode != "RGB"
                or p.format != "PNG"
                or p.size != t.size
                or t.size != (item["width"], item["height"])
            ):
                raise ValueError(f"Expected a full resolution RGB PNG for {name}")
        rows.append(
            {
                "image_name": name,
                "prediction_path": str(pred),
                "ground_truth_path": str(gt),
            }
        )
    vgg = weights / "vgg16-397923af.pth"
    if weights.resolve().name != "checkpoints":
        raise ValueError("--weights must point to the torch hub checkpoints directory")
    validate_metric_reference(
        contract=RGB,
        metric_reference_root=upstream,
        vgg16_weights=vgg,
        lpips_vgg_weights=weights / "vgg.pth",
    )
    per_view, summary = compute_metrics(
        rows=rows,
        contract=RGB,
        metric_reference_root=upstream,
        vgg16_weights=vgg,
        device=device,
    )
    summary["views"] = [
        {k: r[k] for k in ("image_name", "PSNR", "SSIM", "LPIPS_VGG")} for r in per_view
    ]
    return summary
