"""Visibility-v3 bridge. Import inside the method's own PyTorch process."""

import ctypes
from threading import Lock

from .readout import selected_pixels, reduce_layers, write_packet

_LOCK = Lock()


def _sof_render(rasterizer, render, trace):
    """The patched SOF renderer uses separate color, moment and reciprocal passes."""
    original = rasterizer.forward
    primary_calls = 0

    def forward(self, *args, **kwargs):
        nonlocal primary_calls
        colors = kwargs.get("colors_precomp")
        primary = (
            colors is not None
            and colors.ndim == 2
            and colors.shape[1] == 3
            and bool((colors[:, 0] == 1).all())
            and bool((colors[:, 2] == colors[:, 1] * colors[:, 1]).all())
        )
        if not primary:
            return original(self, *args, **kwargs)
        primary_calls += 1
        if primary_calls > 1:
            raise ValueError("Multiple SOF moment passes")
        return trace(lambda: original(self, *args, **kwargs))

    rasterizer.forward = forward
    try:
        result = render()
        if primary_calls != 1:
            raise ValueError("Missing SOF moment pass")
        return result
    finally:
        rasterizer.forward = original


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

        def trace(call):
            torch.cuda.synchronize()
            if select(*(v.data_ptr() for v in (mask, count, z, weight, ids)), capacity):
                raise RuntimeError("Cannot bind layer trace")
            try:
                return call()
            finally:
                try:
                    torch.cuda.synchronize()
                finally:
                    if select(None, None, None, None, None, 0):
                        raise RuntimeError("Trace unbind failed; stop this process")

        if binding["method_id"] == "sof":
            import diff_gaussian_rasterization as dr

            if dr._C is not extension:
                raise ValueError("SOF and trace must use the same compiled extension")
            result = _sof_render(dr.GaussianRasterizer, render, trace)
        else:
            result = trace(render)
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
