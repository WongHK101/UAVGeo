"""Visibility-v3 bridge. Import inside the method's own PyTorch process."""

import ctypes
from threading import Lock

from .readout import selected_pixels, reduce_layers, write_packet

_LOCK = Lock()


def capture(extension, render, path, pose, binding, marks=None, capacity=1024):
    """Call a single-view zero-argument renderer with raw moments enabled.

    extension is the loaded instrumented torch _C module. Coordinates are
    zero-based (u, v) pairs for this image; omit marks for the depth grid.
    Run on the current CUDA device without other concurrent rendering.
    """
    import torch

    camera, _ = pose
    w, h = int(camera.width), int(camera.height)
    if (marks is None) != (binding["product"] == "depth"):
        raise ValueError("Pass marks only for position queries")
    pixels = selected_pixels(w, h, marks)
    n = len(pixels)
    if n == 0 or capacity < 1 or n * capacity >= 2**31 or w * h >= 2**31:
        raise ValueError("Empty or oversized capture")
    select = ctypes.CDLL(extension.__file__).select_pixels
    select.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int]
    select.restype = ctypes.c_int
    with _LOCK, torch.no_grad():
        slots = torch.as_tensor(pixels, dtype=torch.long, device="cuda")
        mask = torch.zeros(h * w, dtype=torch.int32, device="cuda")
        mask[slots] = torch.arange(1, n + 1, device="cuda", dtype=torch.int32)
        count = mask.new_zeros(n)
        z = torch.empty((n, capacity), dtype=torch.float32, device="cuda")
        weight, ids = torch.empty_like(z), mask.new_empty((n, capacity))
        torch.cuda.synchronize()
        if select(*(v.data_ptr() for v in (mask, count, z, weight, ids)), capacity):
            raise RuntimeError("Cannot bind layer trace")
        try:
            result = render()
        finally:
            try:
                torch.cuda.synchronize()
            finally:
                if select(None, None, None, None, None, 0):
                    raise RuntimeError("Trace unbind failed; stop this process")
        peak = int(count.max())
        if peak > capacity:
            raise ValueError(f"Trace overflow ({peak} > {capacity}); discard this view")
        raw = result["raw_metric_depth_accumulators"]
        if raw.shape[-2:] != (h, w):
            raise ValueError("Renderer dimensions differ from the registered camera")
        a, m1 = raw.reshape(-1, h * w)[:2, slots].cpu().numpy()
        # Copy only the live prefix and clear unused slots before reduction.
        blank = torch.arange(peak, device="cuda")[None, :] >= count[:, None]
        layers = [v[:, :peak].masked_fill(blank, 0).cpu().numpy() for v in (z, weight)]
        packet = reduce_layers(binding, w, h, pixels, a, m1, *layers)
    return write_packet(path, binding, pose, packet)
