"""Instrument a NEW copy of a raw-moment rasterizer before compiling it."""

import argparse
from pathlib import Path
import shutil

HOOKS = {
    "3dgs_original": ("accumulated_alpha += weight;", "camera_z,weight"),
    "metrogs": ("metric_depth_second_moment += depth * depth * w;", "depth,w"),
    "2dgs": ("D2 += depth * depth * w;", "depth,w"),
    "citygaussian_v2": ("D2 += depth * depth * alpha * T;", "depth,alpha*T"),
    "pgsr": (
        "All_map[ch] += all_map[collected_id[j] * ALL_MAP + ch] * alpha * T;",
        "all_map[collected_id[j]*ALL_MAP+5],alpha*T",
    ),
    "rade_gs": ("const float aT = alpha * T;", "collected_feature[j+3*BLOCK_SIZE],aT"),
    "qgs": ("C[DEPTH_OFFSET] += camera_z * weight;", "camera_z,weight"),
    "sof": (
        "C[CHANNELS * 2 + 1] += alpha * T;",
        "features[collected_id[j]*CHANNELS+1],alpha*T",
    ),
}


def inject(src, needle, args, *, guard=False):
    if src.count(needle) != 1 or "save_layer(" in src:
        raise ValueError(f"Expected exactly one uninstrumented hook: {needle}")
    call = f"save_layer({args});"
    if guard:
        call = "#ifdef UAV_FORWARD\n" + call + "\n#endif"
    return src.replace(needle, needle + "\n" + call + "\n")


def instrument(method, source, target):
    if target.exists() or target.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a new directory outside the source")
    needle, args = HOOKS[method]
    forward = Path("cuda_rasterizer") / (
        "render_forward.cu" if method == "rade_gs" else "forward.cu"
    )
    ident = (
        "point_list[range.x + i*BLOCK_SIZE+j]"
        if method == "rade_gs"
        else "collected_id[j]"
    )
    code = (source / forward).read_text(encoding="utf-8")
    changes = {
        forward: '#define UAV_FORWARD\n#include "trace.cuh"\n'
        + inject(code, needle, f"pix_id,{ident},{args}")
    }
    if method == "qgs":
        header = forward.parent / "stopthepop_QGS/resorted_render.cuh"
        for path, token in (
            (forward, "depths[collected_id[j]]"),
            (header, "depths[sort_ids[0]]"),
        ):
            raw = (source / path).read_text(encoding="utf-8")
            if "camera_z=" + token + ";" not in "".join(raw.split()):
                raise ValueError("QGS evaluation requires center_z in BOTH branches")
        changes[header] = inject(
            raw, needle, "pix_id,sort_ids[0],camera_z,weight", guard=True
        )
    if method == "sof":
        header = forward.parent / "stopthepop/hierarchical_render.cuh"
        key = "blend_data.C[ch] += features[id * CHANNELS + ch] * alpha * blend_data.T;"
        changes[header] = inject(
            (source / header).read_text(encoding="utf-8"),
            key,
            "W*pixpos.y+pixpos.x,id,features[id*CHANNELS+1],alpha*blend_data.T",
            guard=True,
        ).replace("save_layer(", "if(pixpos.x<W && pixpos.y<H) save_layer(")
    shutil.copytree(
        source,
        target,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.so", "*.o", "build"),
    )
    shutil.copyfile(
        Path(__file__).with_name("trace.cuh"), target / forward.parent / "trace.cuh"
    )
    for path, code in changes.items():
        (target / path).write_text(code, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=sorted(HOOKS))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    a = parser.parse_args()
    instrument(a.method, a.source, a.target)
