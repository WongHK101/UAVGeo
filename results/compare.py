"""Reproduce the paired F@10 cm comparisons using only the published CSV files."""

import csv
from pathlib import Path
from math import isclose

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
        for label, values in (("Depth", depth), ("Mesh", mesh)):
            method = max(sorted(paired), key=values.get)
            print(f"  {label}: {method} ({values[method]:.4f})")
    print("100K / 3DGS: depth sampling, same model")
    for r in read("view_support"):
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
