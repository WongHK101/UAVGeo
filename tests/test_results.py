"""The public result tables and their relation to the view-support example."""

import csv
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "results" / (name + ".csv")).open(
        newline="", encoding="utf-8"
    ) as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize(
    "track", ["rgb", "checkpoints", "heldout_depth", "native_mesh"]
)
def test_public_tables(track):
    data = read(track)
    assert len(data) == len({(r["scene"], r["method"]) for r in data}) == 30
    available = [r for r in data if r["status"].startswith(("COMPLETE", "ADOPTED"))]
    assert [sum(r["scene"] == s for r in available) for s in ("3K", "20K", "100K")] == (
        [9, 5, 4] if track == "native_mesh" else [10, 6, 5]
    )
    for r in data:
        for k, value in list(r.items())[3:]:
            if r in available:
                assert math.isfinite(float(value)), k
            else:
                assert value == ""
        if r in available and "fscore_10cm" in r:
            for cm in (5, 10, 20):
                p, t, f = (
                    float(r[f"{m}_{cm}cm"]) for m in ("precision", "recall", "fscore")
                )
                assert f == pytest.approx(2 * p * t / (p + t), abs=1e-12)
            assert float(r["chamfer_l1_mean_m"]) == pytest.approx(
                (float(r["accuracy_mean_m"]) + float(r["completeness_mean_m"])) / 2,
                abs=1e-12,
            )


def test_depth_primary():
    data = read("heldout_depth")
    main = next(r for r in data if r["scene"] == "100K" and r["method"] == "3DGS")
    held, train = read("view_support")
    assert held["num_views"] == "314" and train["num_views"] == "2196"
    assert held["readout"] == train["readout"] == "Mean"
    for r in (held, train):
        assert int(r["shared_xy_cells_20cm"]) == 3081767 < int(held["xy_cells_20cm"])
        ratio = 3081767 / int(train["xy_cells_20cm"])
        assert float(r["shared_over_training"]) == ratio
        assert round(100 * ratio, 2) == 97.13
    mean = next(
        r
        for r in read("mean_control")
        if r["scene"] == "100K" and r["method"] == "3DGS"
    )
    assert main["fscore_10cm"] != held["fscore_10cm"]
    for metric in set(mean) & set(held):
        assert float(mean[metric]) == pytest.approx(
            float(held[metric]), abs=1e-12, rel=0
        )
    assert float(held["recall_10cm"]) < float(train["recall_10cm"])


def test_paired_residuals_and_surface_scores():
    from collections import defaultdict
    from statistics import median

    groups = defaultdict(list)
    for r in read("point_residuals"):
        e, n, h = (float(r[k + "_m"]) for k in ("east", "north", "height"))
        assert math.hypot(e, n, h) == pytest.approx(
            float(r["error_3d_m"]), abs=1e-9, rel=0
        )
        groups[r["scene"], r["method"], r["readout"]].append((e, n, h))
    assert len(groups) == 42 and sum(map(len, groups.values())) == 228
    assert len(read("marked_views")) == 1491 and len(read("sources")) == 123
    assert len(read("rank_correlations")) == 36
    for readout, product in (("Q50", "checkpoints"), ("Mean", "mean_control")):
        for r in read(product):
            if not r["rmse_3d_m"]:
                continue
            vectors = groups[r["scene"], r["method"], readout]
            assert len(vectors) == (10 if r["scene"] == "100K" else 4)
            for field, idx in (("3d", (0, 1, 2)), ("h", (0, 1)), ("z", (2,))):
                measured = math.sqrt(
                    sum(p[i] ** 2 for p in vectors for i in idx) / len(vectors)
                )
                assert measured == pytest.approx(
                    float(r[f"rmse_{field}_m"]), rel=0, abs=1e-9
                )
    cp = {
        (r["scene"], r["method"]): float(r["rmse_3d_m"])
        for r in read("checkpoints")
        if r["rmse_3d_m"]
    }
    depth = {
        (r["scene"], r["method"]): float(r["fscore_10cm"])
        for r in read("heldout_depth")
        if r["fscore_10cm"]
    }
    mean = {(r["scene"], r["method"]): r for r in read("mean_control")}
    assert cp.keys() == depth.keys() == mean.keys()
    assert sum(cp[k] < float(r["rmse_3d_m"]) for k, r in mean.items()) == 16
    gain = [depth[k] - float(r["fscore_10cm"]) for k, r in mean.items()]
    assert min(gain) > 0 and round(100 * median(gain), 2) == 9.74
    assert round(depth["3K", "QGS"], 6) == 0.936461
    assert round(float(mean["3K", "QGS"]["fscore_10cm"]), 6) == 0.924018
