"""Reproduce the paired F@10 cm comparisons using only the published CSV files."""

import csv
from pathlib import Path
from math import isclose
from statistics import median

BASE = Path(__file__).resolve().parent
TABLES = ("rgb", "checkpoints", "heldout_depth", "native_mesh")


def read(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def scores(name, scene):
    return {
        r["method"]: float(r["fscore_10cm"])
        for r in read(name)
        if r["scene"] == scene and r["fscore_10cm"]
    }


def main():
    for scene in ("3K", "20K", "100K"):
        depth = scores("heldout_depth", scene)
        mesh = scores("native_mesh", scene)
        paired = depth.keys() & mesh.keys()
        print(f"{scene}: {len(paired)} paired methods | best F@10 cm")
        for label, values in (("Depth (Q50)", depth), ("Mesh", mesh)):
            method = max(sorted(paired), key=values.get)
            print(f"  {label}: {method} ({values[method]:.4f})")

    def indexed(product, field):
        return {
            (r["scene"], r["method"]): float(r[field])
            for r in read(product)
            if r[field]
        }

    cp = indexed("checkpoints", "rmse_3d_m")
    depth = indexed("heldout_depth", "fscore_10cm")
    mean = indexed("mean_control", "rmse_3d_m")
    surf = indexed("mean_control", "fscore_10cm")
    if not cp.keys() == depth.keys() == mean.keys() == surf.keys():
        raise ValueError("Model sets differ between paired readouts")
    gain = [depth[k] - surf[k] for k in depth]
    print(
        f"Q50 vs Mean ({len(cp)} pairs): lower 3D RMSE in {sum(cp[k]<mean[k] for k in cp)}, "
        f"higher F@10 cm in {sum(g>0 for g in gain)}; median gain {100*median(gain):.2f} pp"
    )
    print("100K / 3DGS: same model, Mean fixed")
    rows = read("view_support")
    held, train = rows
    if (held["views"], train["views"]) != ("heldout", "train"):
        raise ValueError("Expected held-out and training footprints")
    shared = int(held["shared_xy_cells_20cm"])
    coverage = shared / int(train["xy_cells_20cm"])
    if not 0 < shared <= min(int(r["xy_cells_20cm"]) for r in rows):
        raise ValueError("Invalid footprint intersection")
    print(f"  Horizontal coverage: {shared:,} / {int(train['xy_cells_20cm']):,} = {coverage:.2%}")
    for r in rows:
        if (r["readout"] != "Mean" or int(r["shared_xy_cells_20cm"]) != shared
                or not isclose(float(r["shared_over_training"]), coverage, abs_tol=1e-12)):
            raise ValueError("Inconsistent view comparison")
        p, r10, f = (
            float(r[key + "_10cm"]) for key in ("precision", "recall", "fscore")
        )
        if not isclose(f, 2 * p * r10 / (p + r10), abs_tol=1e-12):
            raise ValueError("Inconsistent F-score")
        print(
            f"  {r['views']:>7} n={r['num_views']:>4}  P={p:.2%} R={r10:.2%} F={f:.4f}"
        )


if __name__ == "__main__":
    main()
