"""Visibility reductions and public command contracts, without a GPU."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from uavgeo import inputs, readout as r
from uavgeo.cameras import Camera, Image
from uavgeo.__main__ import parser


def pose():
    return (
        Camera(1, "PINHOLE", 8, 8, np.array([4.0, 4.0, 0.0, 0.0])),
        Image(1, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1, "a.JPG"),
    )


def test_sparse_pool_before_readout():
    b = r.identity("gsprior", "a" * 64, "position", 3.0)
    pixels = r.selected_pixels(8, 8, [(0.5, 0.5)])
    np.testing.assert_array_equal(pixels, [0, 1, 8, 9])
    z = np.array([[1], [2], [3], [10]])
    a = np.array([0.1, 0.1, 0.1, 0.8])
    d = r.reduce_layers(b, 8, 8, pixels, a, z[:, 0] * a, z, a[:, None])
    assert r.at_mark(d, 0.5, 0.5, 8, 8) == 30  # not 12 (bilinear median map)
    assert r.at_mark(d, 0.5, 0.5, 8, 8, "Mean") == pytest.approx(3 * 8.6 / 1.1)
    assert r.at_mark(d, 7.0, 7.0, 8, 8) is None
    assert r.at_mark(d, 0.0, 0.0, 8, 8) == 3
    assert r.at_mark({**d, "weight": d["weight"] * 1e-7}, 0.5, 0.5, 8, 8) is None
    with pytest.raises(ValueError, match="Missing"):
        r.at_mark(d, 1.0, 1.0, 8, 8)


def test_grid_contract_and_pose(tmp_path):
    b = r.identity("qgs", "a" * 64, "depth", 1.0)
    pixels = r.selected_pixels(8, 8)
    w = np.array([[0.25, 0.25], [0.49, 0], [0.6, 0.4], [0.1, 0.5]])
    z = np.array([[4.0, 2.0], [1.0, 0.0], [-1.0, 10.0], [1.0, 5.0]])
    a, m = w.sum(1), (z * w).sum(1)
    p = r.reduce_layers(b, 8, 8, pixels, a, m, z, w)
    q, ok = r.grid(p)
    assert q[0, 0] == 2 and ok.tolist() == [[True, False], [False, True]]
    assert r.grid(p, "Mean")[1].sum() == 3
    with pytest.raises(ValueError, match="moment"):
        r.reduce_layers(b, 8, 8, pixels, a, m + 1, z, w)
    with pytest.raises(ValueError, match="unit"):
        r.identity("qgs", "a" * 64, "depth", 2)
    report = tmp_path / "report.json"
    path = tmp_path / "manifest.json"
    row = r.write_packet(tmp_path / "view.npz", b, pose(), p)
    report.write_text(json.dumps(dict(**b, status="FAIL")))
    with pytest.raises(ValueError, match="passing"):
        r.write_manifest(path, "3K", b, report, [row])
    report.write_text(json.dumps(dict(**b, status="PASS")))
    r.write_manifest(path, "3K", b, report, [row])
    rows = inputs.packet_index("3K", path, {"a.JPG"})
    packet = inputs.load_packet(tmp_path, rows["a.JPG"], *pose())
    np.testing.assert_array_equal(r.grid(packet)[1], ok)
    alt = pose()
    alt[1].tvec[0] = 1
    with pytest.raises(ValueError, match="camera"):
        inputs.load_packet(tmp_path, row, *alt)
    doc = json.loads(path.read_text())
    doc["depth_term"] = "intersection"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="depth_term"):
        inputs.packet_index("3K", path, {"a.JPG"})


def test_both_qgs_paths(tmp_path):
    f = Path(__file__).resolve().parents[1] / "patches" / "visibility" / "instrument.py"
    spec = importlib.util.spec_from_file_location("instrument", f)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    src, out = tmp_path / "source", tmp_path / "instrumented"
    branch = src / "cuda_rasterizer" / "stopthepop_QGS"
    branch.mkdir(parents=True)
    header = branch / "resorted_render.cuh"
    forward = branch.parent / "forward.cu"
    for file, idx in ((header, "sort_ids[0]"), (forward, "collected_id[j]")):
        file.write_text(
            f"const float camera_z = depths[{idx}];\nC[DEPTH_OFFSET] += camera_z * weight;"
        )
    tool.instrument("qgs", src, out)
    for path in (header, forward):
        assert "save_layer(" in (out / path.relative_to(src)).read_text()
        assert "save_layer(" not in path.read_text()
    header.write_text(header.read_text().replace("depths[sort_ids[0]]", "intersection"))
    with pytest.raises(ValueError, match="center_z"):
        tool.instrument("qgs", src, tmp_path / "bad")


def test_default_readout():
    for track, last in (("depth", "--lidar"), ("position", "--points")):
        args = [
            track,
            "3K",
            "--inputs",
            "a",
            "--protocol",
            "b",
            "--manifest",
            "c",
            "--output",
            "d",
            last,
            "e",
        ]
        assert parser().parse_args(args).readout == "Q50"
        assert parser().parse_args(args + ["--readout", "Mean"]).readout == "Mean"


def test_sof_records_one_moment_pass_and_restores_renderer():
    from uavgeo.capture import _sof_render

    class Rasterizer:
        def forward(self, colors_precomp=None):
            return colors_precomp

    rasterizer = Rasterizer()
    original = Rasterizer.forward
    log = []

    def trace(call):
        log.append(call())
        return log[-1]

    moments = np.array([[1.0, 2.0, 4.0], [1.0, 3.0, 9.0]])

    def render():
        return [
            rasterizer.forward(colors_precomp=c)
            for c in (None, moments, np.array([[0.5, 0, 0], [1 / 3, 0, 0]]))
        ]

    assert _sof_render(Rasterizer, render, trace)[1] is moments
    assert len(log) == 1 and log[0] is moments and Rasterizer.forward is original
    with pytest.raises(ValueError, match="Missing SOF"):
        _sof_render(Rasterizer, lambda: rasterizer.forward(), trace)
    with pytest.raises(ValueError, match="Multiple SOF"):
        _sof_render(Rasterizer, lambda: (render(), render()), trace)
    assert Rasterizer.forward is original
