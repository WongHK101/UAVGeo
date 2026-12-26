"""Input contract of the separate Fig. 7 comparison."""

import pytest

from uavgeo.__main__ import check_view_pair
from uavgeo.readout import SCHEMA


def test_pair():
    info = dict(method_id="3dgs_original", model_sha256="1" * 64,
                readout="Mean", packet_schema=SCHEMA, depth_term="center_z",
                main_protocol=False, product="train_sensitivity", views=2196)
    held = dict(info, product="heldout_depth", track="depth", scene="100K",
                metrics={"recall_10cm": 0.2}, views=314)
    check_view_pair(info, held, 314)
    for field, value in (
        ("model_sha256", "2" * 64), ("method_id", "pgsr"),
        ("model_sha256", None), ("model_sha256", "invalid"),
        ("packet_schema", "legacy_moments"), ("readout", "Q50"),
        ("depth_term", "plane_z"), ("main_protocol", True)
    ):
        with pytest.raises(ValueError):
            check_view_pair({**info, field: value}, held, 314)
        with pytest.raises(ValueError):
            check_view_pair(info, {**held, field: value}, 314)
    for field, value in (
        ("scene", "3K"), ("track", "position"), ("product", "train_sensitivity"),
        ("views", 313), ("metrics", {})
    ):
        with pytest.raises(ValueError):
            check_view_pair(info, {**held, field: value}, 314)
