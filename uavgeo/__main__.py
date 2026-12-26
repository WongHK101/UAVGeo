"""Command-line interface for the four UAVGeo evaluation tracks."""

import argparse
import json
from pathlib import Path

from .inputs import SCENES, alignment, packet_index, targets, views

CORE = tuple(k for k, s in SCENES.items() if "lidar_sha256" in s)


def parser():
    p = argparse.ArgumentParser(prog="python -m uavgeo", description=__doc__)
    commands = p.add_subparsers(dest="track", required=True)
    for name, description in [
        ("check", "Verify released cameras, survey roles and point bindings"),
        ("rgb", "Evaluate full-resolution held-out RGB predictions"),
        ("position", "Estimate surveyed check-point residuals"),
        ("depth", "Evaluate a surface from the held-out depth packets"),
        ("mesh", "Evaluate the method's native postprocessed mesh"),
    ]:
        sub = commands.add_parser(name, help=description)
        surface = name in {"depth", "mesh"}
        sub.add_argument("scene", choices=CORE if surface else SCENES)
        if name != "mesh":
            sub.add_argument(
                "--inputs", type=Path, required=True, help="formal_inputs directory"
            )
        if name != "rgb":
            sub.add_argument(
                "--protocol",
                type=Path,
                required=True,
                help="Directory with scenes/ and observation_semantics.csv",
            )
        if name in {"check", "position"}:
            sub.add_argument(
                "--points", type=Path, required=True, help="Corrected survey point CSV"
            )
        if name in {"position", "depth"}:
            sub.add_argument(
                "--readout",
                choices=("Q50", "Mean"),
                default="Q50",
                help="Visibility-weighted median (default) or Mean control",
            )
            sub.add_argument(
                "--manifest",
                type=Path,
                required=True,
                help="Depth export manifest next to .npz files",
            )
            sub.add_argument(
                "--conformance",
                type=Path,
                help="Relocated adapter report; original digest required",
            )
        if surface:
            sub.add_argument(
                "--lidar", type=Path, required=True, help="Unmodified scene LAZ file"
            )
        if name == "depth":
            sub.add_argument(
                "--train-sensitivity",
                action="store_true",
                help="100K view-support check, excluded from the main table",
            )
            sub.add_argument(
                "--heldout-result", type=Path,
                help="Matching 100K 3DGS Mean result for --train-sensitivity",
            )
        if name == "mesh":
            sub.add_argument("--mesh", type=Path, required=True)
            sub.add_argument(
                "--normalization",
                type=Path,
                help="Inverse normalization parameters for normalized model units",
            )
        if name == "rgb":
            sub.add_argument("--predictions", type=Path, required=True)
            sub.add_argument("--upstream", type=Path, required=True)
            sub.add_argument("--weights", type=Path, required=True)
            sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if name != "check":
            sub.add_argument(
                "--output",
                type=Path,
                required=True,
                help="New JSON file (will not overwrite)",
            )
    return p


def depth_info(a, index):
    row = next(iter(index.values()))
    return dict(
        readout=a.readout,
        main_protocol=a.readout == "Q50",
        packet_schema=row.get("packet_schema", "legacy_moments"),
        method_id=row.get("method_id"),
        model_sha256=row.get("model_sha256"),
        depth_term=row.get("depth_term"),
    )


def check_view_pair(info, held, expected_views):
    """Bind the two view sets before processing any training-view depths."""
    from .readout import SCHEMA, identity

    model = info.get("model_sha256")
    if not isinstance(model, str):
        raise ValueError("View comparison requires a model digest")
    binding = identity("3dgs_original", model, "depth", 1.0)
    fields = dict(
        readout="Mean", packet_schema=SCHEMA, method_id=binding["method_id"],
        model_sha256=model, depth_term=binding["depth_term"], main_protocol=False,
    )
    for row in (info, held):
        if any(row.get(key) != value for key, value in fields.items()):
            raise ValueError("Expected matching visibility-v3 3DGS Mean results")
    if (held.get("scene"), held.get("track"), held.get("product"), held.get("views")) != (
        "100K", "depth", "heldout_depth", expected_views
    ) or not held.get("metrics"):
        raise ValueError("Expected the complete held-out result for 100K")


def evaluate(a):
    scene = a.scene
    if a.track == "rgb":
        from .rgb import score_rgb

        return score_rgb(
            scene, a.inputs, a.predictions, a.upstream, a.weights, a.device
        )
    sim3 = alignment(scene, a.protocol)
    if a.track != "mesh":
        rows, poses = views(scene, a.inputs)
    if a.track in {"check", "position"}:
        xyz, obs = targets(scene, a.protocol, a.points)
        for role in ("control", "checkpoint"):
            names = {r["point_name"] for r in obs if r["active_role"] == role}
            if names != set(sim3[role + "_points"]) or not names.issubset(xyz):
                raise ValueError("Point roles do not match the registered scene")
        if not all(r["image_name"] in rows for r in obs):
            raise ValueError("Observation outside the registered camera set")
        if a.track == "check":
            return {
                "views": len(poses),
                "heldout": sum(r["role"] == "test" for r in rows.values()),
                "observations": len(obs),
                "controls": len(sim3["control_points"]),
                "checkpoints": len(sim3["checkpoint_points"]),
            }
        from .depth import position

        names = {r["image_name"] for r in obs if r["active_role"] == "checkpoint"}
        index = packet_index(
            scene,
            a.manifest,
            names,
            a.conformance,
            exact=False,
            readout=a.readout,
            product="position",
        )
        if not index.keys() <= rows.keys():
            raise ValueError("Unexpected camera in the position packets")
        return {
            **depth_info(a, index),
            **position(a.manifest.parent, index, poses, sim3, xyz, obs, a.readout),
        }

    from .surface import frame, load_lidar, score

    roi, origin = frame(scene)
    if a.track == "depth":
        from .depth import depth_surface

        if a.train_sensitivity and a.readout != "Mean":
            raise ValueError("The view-support comparison fixes --readout Mean")
        if a.train_sensitivity and scene != "100K":
            raise ValueError("The training-view case is only defined on 100K")
        if a.train_sensitivity != (a.heldout_result is not None):
            raise ValueError("Use --train-sensitivity and --heldout-result together")
        role = "train" if a.train_sensitivity else "test"
        names = {n for n, r in rows.items() if r["role"] == role}
        index = packet_index(scene, a.manifest, names, a.conformance, readout=a.readout)
        info = {
            "product": "train_sensitivity" if a.train_sensitivity else "heldout_depth",
            "views": len(index),
            **depth_info(a, index),
        }
        if a.train_sensitivity:
            import hashlib

            payload = a.heldout_result.read_bytes()
            check_view_pair(info, json.loads(payload),
                            sum(r["role"] == "test" for r in rows.values()))
            info["heldout_result_sha256"] = hashlib.sha256(payload).hexdigest()
        surface = depth_surface(
            a.manifest.parent, index, poses, sim3, roi, origin, a.readout
        )
    else:
        from .mesh import mesh_surface, DENSITY, SEED

        norm = (
            json.loads(a.normalization.read_text(encoding="utf-8"))
            if a.normalization
            else None
        )
        surface = mesh_surface(a.mesh, sim3, roi, origin, norm)
        info = {"product": "native_mesh", "samples_per_m2": DENSITY, "seed": SEED}
    return {**info, "metrics": score(surface, load_lidar(scene, a.lidar))}


def main():
    a = parser().parse_args()
    if getattr(a, "output", None) and a.output.exists():
        raise FileExistsError(a.output)
    result = {"scene": a.scene, "track": a.track, **evaluate(a)}
    if a.track == "check":
        print(json.dumps(result))
        return
    payload = json.dumps(result, allow_nan=False, indent=2)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as out:
        out.write(payload + "\n")


if __name__ == "__main__":
    main()
