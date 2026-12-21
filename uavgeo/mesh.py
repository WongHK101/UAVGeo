"""Area sampling of native postprocessed triangle meshes, in the shared ROI."""

import math

import numpy as np

from .surface import ExactUnion, VOXEL_M, voxel_batch_ids, voxel_centers_local

DENSITY = 10_000
SEED = 20260912


def to_metric(vertices, sim3, normalization=None):
    from pyproj import Transformer

    xyz = np.asarray(vertices, dtype=np.float64)
    if normalization is not None:
        # x_norm = (x_colmap + translate) * scale; invert BOTH terms.
        xyz = xyz * normalization["original_colmap_units_per_normalized_unit"]
        xyz = xyz - np.asarray(normalization["translate_original_colmap"])
    t = sim3["transform"]
    target = t["scale"] * (xyz @ np.asarray(t["rotation"]).T) + np.asarray(
        t["translation"]
    )
    transformer = Transformer.from_crs(4545, 32649, always_xy=True)
    e, n = transformer.transform(target[:, 0], target[:, 1])
    # Common Sim(3) already predicts normal height. Only LiDAR needed the
    # ellipsoid-to-normal offset; applying it again here would be an error.
    return np.column_stack((e, n, target[:, 2])).astype(np.float64)


def clip_polygon(poly, axis, bound, lower):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ina = a[axis] >= bound if lower else a[axis] <= bound
        inb = b[axis] >= bound if lower else b[axis] <= bound
        if ina:
            out.append(a)
        if ina != inb:
            t = (bound - a[axis]) / (b[axis] - a[axis])
            p = a + t * (b - a)
            p[axis] = bound
            out.append(p)
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def clip_triangles(triangles, bounds):
    """Exact rectangle-prism clipping, including triangles crossing its edge.

    Never closes holes or caps the cut boundary. There is no vertical crop.
    """
    tri = np.asarray(triangles, dtype=np.float64)
    if not np.isfinite(tri).all():
        raise ValueError("non-finite mesh vertices")
    xmin, ymin, xmax, ymax = bounds
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    outside = (
        (hi[:, 0] < xmin) | (lo[:, 0] > xmax) | (hi[:, 1] < ymin) | (lo[:, 1] > ymax)
    )
    inside = (
        (lo[:, 0] >= xmin)
        & (hi[:, 0] <= xmax)
        & (lo[:, 1] >= ymin)
        & (hi[:, 1] <= ymax)
    )
    pieces = [tri[inside]]
    boundary = []
    for polygon in tri[~outside & ~inside]:
        for axis, value, lower in [
            (0, xmin, True),
            (0, xmax, False),
            (1, ymin, True),
            (1, ymax, False),
        ]:
            polygon = clip_polygon(polygon, axis, value, lower)
            if len(polygon) < 3:
                break
        for k in range(1, len(polygon) - 1):
            boundary.append([polygon[0], polygon[k], polygon[k + 1]])
    if boundary:
        pieces.append(np.asarray(boundary))
    clipped = np.concatenate(pieces)
    areas = triangle_areas(clipped)
    return clipped[areas > 0]


def triangle_areas(triangles):
    return 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )


def sample_batches(triangles, density, seed=20260912, chunk=250000):
    """Uniform area-weighted IID samples; same stream at higher density.

    Three random numbers per point, fixed chunk size, no dependence on method.
    Sample count follows physical triangle area, never vertex count.
    """
    areas = triangle_areas(triangles)
    total = float(areas.sum())
    if not math.isfinite(total) or total <= 0 or density <= 0:
        raise ValueError("empty surface or invalid sample density")
    n = math.ceil(total * density)
    cdf = np.cumsum(areas)
    rng = np.random.default_rng(seed)
    for start in range(0, n, chunk):
        u = rng.random((min(chunk, n - start), 3))
        indices = np.searchsorted(cdf, u[:, 0] * total, side="right")
        t = triangles[np.minimum(indices, len(triangles) - 1)]
        r = np.sqrt(u[:, 1:2])
        yield (
            (1 - r) * t[:, 0] + r * (1 - u[:, 2:3]) * t[:, 1] + r * u[:, 2:3] * t[:, 2]
        )


def mesh_surface(path, sim3, roi, origin, normalization=None):
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("Expected a native triangle mesh, not Gaussian centres")
    if (mesh.faces < 0).any() or (mesh.faces >= len(mesh.vertices)).any():
        raise ValueError("Invalid triangle index")
    vertices = to_metric(mesh.vertices, sim3, normalization)
    bounds = np.asarray(roi.bounds) - origin[[0, 1, 0, 1]]
    tri = clip_triangles(vertices[mesh.faces] - origin, bounds)
    union = ExactUnion()
    zero = np.zeros(3, dtype=np.float64)
    for xyz in sample_batches(tri, DENSITY, SEED):
        union.add(voxel_batch_ids(xyz, VOXEL_M, zero))
    return voxel_centers_local(union.finish(), VOXEL_M)
