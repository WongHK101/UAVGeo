"""Derive a NEW reference table from adopted E/N/normal height, never copy stale derivatives.

CLI requires explicit inputs and a fresh output path. The frozen original release
is not an output target. G39's missing ellipsoid height is retained as missing.
The polynomial reproduces the recorded receiver convention, not an independent
datum calibration. pyproj and NumPy are CPU-only dependencies.
"""

import argparse, csv, json, statistics
from pathlib import Path

VERSION = "HEIGHT_REFERENCE_REVISION_20261104_R1"


def derive(rows, parameters):
    from pyproj import Transformer

    tr = Transformer.from_crs(4545, 32649, always_xy=True)
    ll = Transformer.from_crs(4545, 4490, always_xy=True)
    inv = Transformer.from_crs(32649, 4545, always_xy=True)
    out = []
    for source in rows:
        r = dict(source)
        e, n, H = [
            float(r[k])
            for k in [
                "cgcs2000_gk_cm108_e_m",
                "cgcs2000_gk_cm108_n_m",
                "cgcs2000_normal_height_m",
            ]
        ]
        x, y = tr.transform(e, n)
        lon, lat = ll.transform(e, n)
        er, nr = inv.transform(x, y)
        if max(abs(er - e), abs(nr - n)) >= 1e-5:
            raise ValueError("Horizontal CRS round trip failed")
        r.update(
            derived_wgs84_utm49n_e_m=repr(x),
            derived_wgs84_utm49n_n_m=repr(y),
            derived_cgcs2000_longitude_deg=repr(lon),
            derived_cgcs2000_latitude_deg=repr(lat),
        )
        if source["wgs84_ellipsoid_height_m"].strip():
            X = n - parameters["X0"]
            Y = e - parameters["Y0"]
            if any(parameters.get(k, 0) != 0 for k in ["A3", "A4", "A5"]):
                raise ValueError("Expected the recorded affine height model")
            # Match the receiver computation order before adding the normal height.
            correction = parameters["A0"] + parameters["A1"] * X + parameters["A2"] * Y
            r["wgs84_ellipsoid_height_m"] = repr(H + correction)
        r["derived_fields_version"] = VERSION
        r["derivation"] = (
            "UTM from adopted EPSG:4545 using existing EPSG:32649 transform; height from recorded receiver polynomial; E/N/H and eligibility unchanged"
        )
        out.append(r)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--parameters", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with a.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = derive(rows, json.loads(a.parameters.read_text(encoding="utf-8")))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    paired = [
        float(r["cgcs2000_normal_height_m"]) - float(r["wgs84_ellipsoid_height_m"])
        for r in out
        if r["wgs84_ellipsoid_height_m"]
    ]
    print(
        json.dumps(
            {
                "version": VERSION,
                "point_rows": len(out),
                "paired_rows": len(paired),
                "offset_m": statistics.median(paired),
            }
        )
    )


if __name__ == "__main__":
    main()
