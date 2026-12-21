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
    for metric in set(main) & set(held):
        assert main[metric] == held[metric]
    assert float(held["recall_10cm"]) < float(train["recall_10cm"])
