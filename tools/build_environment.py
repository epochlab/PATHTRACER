"""Builds an environment glTF from a layout JSON (tools/corridor_layout.json): wall polylines as boxes, a floor, hazards and a goal.

Usage: python tools/build_environment.py ASSET_ROOT LAYOUT

Geometry only, in metres, +Y up, the corridor running down -Z: colours, checkers and lighting are the scene file's, so trials can vary them
without regenerating. Nodes: walls, floor, hazard0.. (nearest first), goal. uv is in metres, so a checker's cellSize is a length.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FLOAT, UINT = 5126, 5125  # glTF componentType: float32, uint32
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963  # glTF bufferView targets

Layout = dict[str, Any]
Vec = NDArray[np.float64]
Point = tuple[float, float]
Segment = tuple[Point, Point]
Quad = tuple[Vec, Vec, Vec, Vec]
Mesh = tuple[Vec, Vec, Vec, NDArray[np.int64]]  # positions, normals, uvs, indices


def side_polyline(sign: float, layout: Layout) -> list[Point]:
    """One side's wall line in plan (x, z), sign -1 left and +1 right, stepping out round each of that side's alcoves."""
    corridor, alcove = layout["corridor"], layout["alcove"]
    x = sign * corridor["halfWidth"]
    xa = sign * (corridor["halfWidth"] + alcove["depth"])
    h = alcove["halfLength"]
    points: list[Point] = [(x, corridor["startZ"])]
    for z in sorted(alcove["leftZ" if sign < 0 else "rightZ"], reverse=True):
        points += [(x, z + h), (xa, z + h), (xa, z - h), (x, z - h)]
    return [*points, (x, corridor["endZ"])]


def wall_segments(layout: Layout) -> list[Segment]:
    """Both side polylines' segments plus the back and end walls joining them."""
    left, right = side_polyline(-1.0, layout), side_polyline(1.0, layout)
    return [*itertools.pairwise(left), *itertools.pairwise(right), (left[0], right[0]), (left[-1], right[-1])]


def wall_box(p0: Point, p1: Point, wall: Layout) -> list[Quad]:
    """The six faces, wound outward, of the box on segment p0-p1, its ends stopping jointRecess short of the neighbour's face."""
    a, b = np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64)
    d = (b - a) / np.linalg.norm(b - a)
    half = wall["thickness"] / 2
    # Lengthened by half the thickness, less the recess, each end: corners close and no two boxes share a coplanar face.
    extension = d * (half - wall["jointRecess"])
    a, b = a - extension, b + extension
    side = np.array([-d[1], d[0]]) * half
    plan = (a - side, b - side, b + side, a + side)
    lo = [np.array([c[0], 0.0, c[1]]) for c in plan]
    hi = [np.array([c[0], wall["height"], c[1]]) for c in plan]
    faces: list[Quad] = [(lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]) for i in range(4)]
    faces += [(hi[0], hi[1], hi[2], hi[3]), (lo[3], lo[2], lo[1], lo[0])]
    centre = np.mean([*lo, *hi], axis=0)
    # A box is convex, so a face is outward exactly when its winding normal points away from the centroid.
    return [f if np.dot(np.cross(f[1] - f[0], f[2] - f[0]), np.mean(f, axis=0) - centre) > 0 else (f[3], f[2], f[1], f[0]) for f in faces]


def quad_mesh(quads: list[Quad]) -> Mesh:
    """Flat-shaded quads, each normal its winding's, uv the metric coordinates in the face's own frame."""
    positions: list[Vec] = []
    normals: list[Vec] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []
    for quad in quads:
        normal = np.cross(quad[1] - quad[0], quad[2] - quad[0])
        normal /= np.linalg.norm(normal)
        u = (quad[1] - quad[0]) / np.linalg.norm(quad[1] - quad[0])
        v = np.cross(normal, u)
        base = len(positions)
        for corner in quad:
            positions.append(corner)
            normals.append(normal)
            uvs.append((float(corner @ u), float(corner @ v)))
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(positions), np.array(normals), np.array(uvs), np.array(indices, dtype=np.int64)


def floor_quad(segments: list[Segment], wall: Layout) -> Quad:
    """The floor under the walls' outer extent, wound so its normal is +Y."""
    plan = np.array([p for segment in segments for p in segment])
    (x0, z0), (x1, z1) = plan.min(axis=0) - wall["thickness"] / 2, plan.max(axis=0) + wall["thickness"] / 2
    return np.array([x0, 0.0, z1]), np.array([x1, 0.0, z1]), np.array([x1, 0.0, z0]), np.array([x0, 0.0, z0])


UnitSphere = tuple[Vec, Vec, NDArray[np.int64]]  # unit normals, (longitude, latitude) in radians, indices


def unit_sphere(rings: int, sectors: int) -> UnitSphere:
    """Latitude-longitude unit sphere wound outward, built once and placed per sphere by sphere()."""
    theta, phi = np.meshgrid(np.linspace(0.0, np.pi, rings + 1), np.linspace(0.0, 2.0 * np.pi, sectors + 1), indexing="ij")
    normals = np.stack([np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi)], axis=-1).reshape(-1, 3)
    angles = np.stack([phi, theta], axis=-1).reshape(-1, 2)
    ring, sector = np.meshgrid(np.arange(rings), np.arange(sectors), indexing="ij")
    i0 = (ring * (sectors + 1) + sector).ravel()
    i1 = i0 + sectors + 1
    upper, lower = np.stack([i0, i0 + 1, i1], axis=-1), np.stack([i0 + 1, i1 + 1, i1], axis=-1)
    # Each pole ring collapses one triangle of its quad to zero area: the north drops the upper, the south the lower.
    keep_upper, keep_lower = ring.ravel() > 0, ring.ravel() < rings - 1
    return normals, angles, np.concatenate([upper[keep_upper], lower[keep_lower]]).ravel()


def sphere(centre: tuple[float, float, float], radius: float, unit: UnitSphere) -> Mesh:
    """The unit sphere placed at centre and scaled to radius; uv is longitude and latitude scaled to the circumference."""
    normals, angles, indices = unit
    return np.asarray(centre) + radius * normals, normals, radius * angles, indices


def nodes(layout: Layout) -> list[tuple[str, Mesh]]:
    """Every named node's mesh: walls, floor, hazards nearest first, goal."""
    wall, corridor, alcove, goal = layout["wall"], layout["corridor"], layout["alcove"], layout["goal"]
    segments = wall_segments(layout)
    walls = quad_mesh([q for p0, p1 in segments for q in wall_box(p0, p1, wall)])
    alcove_x = corridor["halfWidth"] + alcove["depth"] / 2
    hazards = sorted([*((-alcove_x, z) for z in alcove["leftZ"]), *((alcove_x, z) for z in alcove["rightZ"])], key=lambda p: -p[1])
    r, unit = layout["hazardRadius"], unit_sphere(layout["sphere"]["rings"], layout["sphere"]["sectors"])
    return [
        ("walls", walls),
        ("floor", quad_mesh([floor_quad(segments, wall)])),
        *((f"hazard{i}", sphere((x, r, z), r, unit)) for i, (x, z) in enumerate(hazards)),
        ("goal", sphere((0.0, goal["radius"], goal["z"]), goal["radius"], unit)),
    ]


def write_gltf(named: list[tuple[str, Mesh]], gltf_path: Path) -> None:
    """One mesh per node over a single little-endian buffer, each view 4-byte aligned as glTF 2.0 3.6.2.4 requires."""
    blob = bytearray()
    views: list[dict[str, int]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []

    def accessor(array: NDArray[Any], component: int, kind: str, target: int, bounds: bool = False) -> int:
        data = array.astype("<u4" if component == UINT else "<f4").tobytes()
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        blob.extend(data)
        entry: dict[str, Any] = {"bufferView": len(views) - 1, "componentType": component, "count": len(array), "type": kind}
        if bounds:
            entry |= {"min": array.min(axis=0).tolist(), "max": array.max(axis=0).tolist()}
        accessors.append(entry)
        return len(accessors) - 1

    for _, (positions, normals, uvs, indices) in named:
        attributes = {
            "POSITION": accessor(positions, FLOAT, "VEC3", ARRAY_BUFFER, bounds=True),
            "NORMAL": accessor(normals, FLOAT, "VEC3", ARRAY_BUFFER),
            "TEXCOORD_0": accessor(uvs, FLOAT, "VEC2", ARRAY_BUFFER),
        }
        meshes.append({"primitives": [{"attributes": attributes, "indices": accessor(indices, UINT, "SCALAR", ELEMENT_ARRAY_BUFFER)}]})
    bin_path = gltf_path.with_name(gltf_path.stem + "_data.bin")
    document = {
        "asset": {"version": "2.0", "generator": "PATHTRACER tools/build_environment.py"},
        "scene": 0,
        "scenes": [{"name": gltf_path.parent.name, "nodes": list(range(len(named)))}],
        "nodes": [{"name": name, "mesh": i} for i, (name, _) in enumerate(named)],
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"uri": bin_path.name, "byteLength": len(blob)}],
    }
    gltf_path.parent.mkdir(parents=True, exist_ok=True)
    gltf_path.write_text(json.dumps(document, indent=1) + "\n")
    bin_path.write_bytes(bytes(blob))


def main(asset_root: str, layout_path: str) -> None:
    layout: Layout = json.loads(Path(layout_path).read_text())
    named = nodes(layout)
    write_gltf(named, Path(asset_root) / layout["gltfPath"])
    triangles = sum(len(mesh[3]) // 3 for _, mesh in named)
    print(f"{layout['gltfPath']}: {len(named)} nodes, {triangles} triangles")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
