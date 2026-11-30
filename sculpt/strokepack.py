"""Replayable stroke-asset authoring for the sculpting brush.

An *asset pack* bundles, for every practice piece:

* the source mesh (``*.ply``) with provenance and authoring parameters;
* one or more stroke files in the exact JSON format the first-version
  ``SculptKernel`` loads (no loader change is required to play them);
* pre/post reference vertex sets and the expected action-zone displacement
  bounds, so a consumer can detect cross-surface ("face-stringing") errors;
* a manifest with the execution evidence of the build-time replay.

Two truth-labeling schemes are implemented and deliberately compared:

``geodesic``  – ground-truth affected sets come from the geodesic
                (surface) neighborhood of each hit; this is the pack default
                and matches the kernel's selection pipeline.
``shell``     – two independent point labels per shell layer (front/back of
                the thin shell) with no surface graph between them.

For a topology-preserving source the geodesic reference domain is generated
from edge-graph (geodesic) distance. A scan-only source has no faces, hence no
edge graph: its pack is written with ``release_status="unclaimed"`` and every
release criterion is withheld until an operator claims the connection table.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .brush import BrushParams
from .kernel import SculptKernel
from .mesh import MeshData
from .stroke import StrokeRecord, load_strokes, save_strokes

PACK_MANIFEST = "manifest.json"
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- #
# Geodesic sampling
# --------------------------------------------------------------------------- #
def geodesic_path(mesh: MeshData, start: int, goal: int
                  ) -> tuple[list[int], np.ndarray]:
    """Shortest edge-graph path start -> goal via Dijkstra + parent walk-back."""
    from scipy.sparse.csgraph import dijkstra
    dist, predecessors = dijkstra(mesh.adjacency, directed=False,
                                  indices=start, return_predecessors=True)
    if not np.isfinite(dist[goal]):
        raise ValueError("start and goal are not connected on the surface")
    path = [int(goal)]
    while path[-1] != int(start):
        prev = int(predecessors[path[-1]])
        if prev < 0:
            raise ValueError("geodesic path walk-back failed")
        path.append(prev)
    path.reverse()
    return path, dist


def sample_geodesic_polyline(mesh: MeshData, waypoints: list[int],
                             spacing: float) -> np.ndarray:
    """Resample a chain of geodesic paths at roughly uniform arc length."""
    chain: list[int] = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        path, _ = geodesic_path(mesh, int(a), int(b))
        chain.extend(path if not chain else path[1:])
    pts = mesh.vertices[chain]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if arc[-1] <= spacing:
        return pts
    samples = np.interp(np.arange(0.0, arc[-1], spacing), arc,
                        np.arange(len(arc)))
    idx = np.unique(np.round(samples).astype(int))
    out = pts[idx]
    if not np.array_equal(idx[-1], len(pts) - 1):
        out = np.vstack([out, pts[-1]])
    return out


def nearest_vertex(mesh: MeshData, xyz) -> int:
    xyz = np.asarray(xyz, dtype=np.float64)
    return int(np.argmin(np.linalg.norm(mesh.vertices - xyz, axis=1)))


def ray_above(point: np.ndarray, normal: np.ndarray, lift: float,
              side: int = 1
              ) -> tuple[np.ndarray, np.ndarray]:
    """A ray that strikes ``point`` head-on along ``-normal``.

    ``side=-1`` fires from beneath the surface (along +normal), required to
    reach the inward-facing top of a lower shell layer without first hitting
    the upper layer of a stacked thin shell.
    """
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / (np.linalg.norm(normal) or 1.0)
    if side < 0:
        return np.asarray(point, dtype=np.float64) - lift * normal, normal
    return np.asarray(point, dtype=np.float64) + lift * normal, -normal


# --------------------------------------------------------------------------- #
# Variable-pressure input trajectories
# --------------------------------------------------------------------------- #
def variable_pressure(n: int, kind: str = "sine") -> np.ndarray:
    """Pressure in (0, 1]; sharp-crease assets use genuinely varying input."""
    u = np.linspace(0.0, 1.0, max(n, 1))
    if kind == "ramp":
        p = 0.25 + 0.7 * u
    elif kind == "pulse":
        p = 0.3 + 0.65 * np.exp(-((u - 0.5) ** 2) / 0.02)
    else:  # sine
        p = 0.55 + 0.4 * np.sin(2.0 * np.pi * u)
    return np.clip(p, 0.05, 1.0)


@dataclass
class Trajectory:
    """Author-side input: sampled surface points, normals, pressure, times."""

    points: np.ndarray
    normals: np.ndarray
    pressure: np.ndarray
    times: np.ndarray
    label: str
    sides: np.ndarray | None = None  # +1 strike from above, -1 from below

    @classmethod
    def from_polyline(cls, mesh: MeshData, points: np.ndarray, label: str,
                      pressure_kind: str = "sine", dt: float = 0.03,
                      sides: np.ndarray | None = None) -> "Trajectory":
        points = np.asarray(points, dtype=np.float64)
        normals = mesh.vertex_normals()
        ids = [nearest_vertex(mesh, p) for p in points]
        return cls(points=mesh.vertices[ids], normals=normals[ids],
                   pressure=variable_pressure(len(ids), pressure_kind),
                   times=dt * np.arange(len(ids)), label=label,
                   sides=(None if sides is None else np.asarray(sides)))


# --------------------------------------------------------------------------- #
# Labeling schemes
# --------------------------------------------------------------------------- #
def geodesic_truth_labels(mesh: MeshData, hit_points: np.ndarray,
                          radius: float) -> list[list[int]]:
    """Reference stroke domain from geodesic distance to every hit point."""
    labels = []
    for point in np.atleast_2d(hit_points):
        seed = nearest_vertex(mesh, point)
        labels.append([int(v) for v in
                       mesh.geodesic_vertices(np.array([seed]), radius)])
    return labels


def shell_point_labels(mesh: MeshData, hit_points: np.ndarray,
                       layer_z: dict[str, float], radius: float
                       ) -> dict[str, list[list[int]]]:
    """Independent per-layer point labels; no edge graph crosses the gap.

    Vertices are assigned to a layer by their resting z coordinate, then each
    layer keeps its own Euclidean ball labels. Because the lower layer's label
    set is computed independently, a front-surface stroke can never leak into
    it here -- that is the property compared against the geodesic truth.
    """
    z = mesh.vertices[:, 2]
    mid_upper = 0.5 * (layer_z["upper_top"] + layer_z["lower_top"])
    upper_ids = np.nonzero(z > mid_upper)[0]
    lower_ids = np.nonzero(z <= mid_upper)[0]
    out: dict[str, list[list[int]]] = {"upper": [], "lower": []}
    for point in np.atleast_2d(hit_points):
        d2 = ((mesh.vertices - point) ** 2).sum(axis=1)
        inside = d2 <= radius * radius
        out["upper"].append([int(v) for v in upper_ids if inside[v]])
        out["lower"].append([int(v) for v in lower_ids if inside[v]])
    return out


# --------------------------------------------------------------------------- #
# Asset building
# --------------------------------------------------------------------------- #
@dataclass
class StrokeAsset:
    asset_id: str
    purpose: str                  # incise / raise / edge-dress / ...
    mesh_file: str
    stroke_file: str
    params: dict
    source: dict
    labeling: str
    release_status: str
    base_vertices_file: str
    sculpted_vertices_file: str
    reference_sets_file: str
    render_file: str | None = None
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def _write_vertices(path: str, vertices: np.ndarray) -> None:
    np.save(path, np.asarray(vertices, dtype=np.float64))


def play_trajectory(mesh: MeshData, params: BrushParams, traj: Trajectory,
                    lift: float = 2.0) -> SculptKernel:
    """Drive the real kernel along an authored trajectory and record it."""
    kernel = SculptKernel(mesh, params)
    sides = (np.ones(len(traj.points)) if traj.sides is None
             else traj.sides)
    kernel.begin_stroke()
    for i, (point, normal, pressure, t) in enumerate(zip(
            traj.points, traj.normals, traj.pressure, traj.times)):
        origin, direction = ray_above(point, normal, lift,
                                      side=int(sides[i]))
        result = kernel.strike(origin, direction, float(pressure), t=float(t))
        if not result.hit:
            raise RuntimeError(f"trajectory {traj.label}: a stamp missed")
    kernel.end_stroke()
    return kernel


def build_stroke_asset(outdir: str, asset_id: str, purpose: str,
                       mesh: MeshData, params: BrushParams,
                       traj: Trajectory, source: dict,
                       layer_z: dict | None = None,
                       render: bool = True) -> StrokeAsset:
    """Build, replay-verify and persist one stroke asset.

    The same trajectory is executed twice on pristine geometry: once to
    produce the delivered mesh and once through the saved JSON, proving the
    shipped artifact is replayable rather than a canned mesh.
    """
    adir = os.path.join(outdir, asset_id)
    os.makedirs(adir, exist_ok=True)
    base = mesh.vertices.copy()

    kernel = play_trajectory(mesh, params, traj)
    sculpted = mesh.vertices.copy()
    moved = np.linalg.norm(sculpted - base, axis=1) > 1e-12
    moved_ids = [int(v) for v in np.nonzero(moved)[0]]

    mesh_file = f"{asset_id}.ply"
    stroke_file = f"{asset_id}-strokes.json"
    mesh.save(os.path.join(adir, mesh_file))
    save_strokes(os.path.join(adir, stroke_file), kernel.records,
                 meta={"asset_id": asset_id, "purpose": purpose,
                       "schema_version": SCHEMA_VERSION,
                       "source": source, "params": params.to_dict()})

    # Independent replay from the shipped JSON on a pristine topology copy.
    fresh = MeshData(base.copy(), mesh.faces.copy())
    replayer = SculptKernel(fresh, BrushParams())
    replayer.replay(load_strokes(os.path.join(adir, stroke_file)), verify=True)
    replay_error = float(np.abs(fresh.vertices - sculpted).max())

    base_file = f"{asset_id}-base-vertices.npy"
    sculpted_file = f"{asset_id}-sculpted-vertices.npy"
    sets_file = f"{asset_id}-reference-sets.json"
    _write_vertices(os.path.join(adir, base_file), base)
    _write_vertices(os.path.join(adir, sculpted_file), sculpted)

    hit_points = traj.points
    geo_labels = geodesic_truth_labels(mesh, hit_points, params.radius)
    reference = {
        "asset_id": asset_id,
        "moved_vertices": moved_ids,
        "geodesic_truth": geo_labels,
        "pre_vertices": base.tolist() if len(base) <= 4000 else
        _big_reference_note(adir, base_file),
    }
    shell_compare = None
    if layer_z is not None:
        # Label with an engulfing radius so the forbidden lower layer is
        # populated whenever the straight-line ball would cross the gap;
        # the kernel's component/back-face rejection is what keeps it safe.
        engulfing = float(np.linalg.norm(base.max(axis=0) - base.min(axis=0)))
        shell = shell_point_labels(MeshData(base.copy(), mesh.faces.copy()),
                                   hit_points, layer_z,
                                   max(params.radius, engulfing))
        reference["shell_labels"] = shell
        # The shell scheme's upper-layer labels must agree with the moved set
        # and must never contain a lower-layer vertex: the face-string check.
        shell_upper = set().union(*[set(s) for s in shell["upper"]])
        shell_lower = set().union(*[set(s) for s in shell["lower"]])
        geo_union = set().union(*[set(s) for s in geo_labels])
        shell_compare = {
            "geodesic_label_count": len(geo_union),
            "shell_upper_label_count": len(shell_upper),
            "shell_lower_label_count": len(shell_lower),
            "lower_layer_never_labeled": len(shell_lower) == 0,
            "geodesic_minus_shell_upper": len(geo_union - shell_upper),
            "shell_upper_minus_geodesic": len(shell_upper - geo_union),
        }
    with open(os.path.join(adir, sets_file), "w", encoding="utf-8") as fh:
        json.dump(reference, fh)

    displacement = np.linalg.norm(sculpted - base, axis=1)
    evidence = {
        "strikes": sum(len(r.strikes) for r in kernel.records),
        "moved_vertex_count": len(moved_ids),
        "max_displacement": float(displacement.max()),
        "mean_displacement_moved": float(displacement[moved].mean()
                                         if moved_ids else 0.0),
        "replay_max_abs_error": replay_error,
        "pressure_min": float(traj.pressure.min()),
        "pressure_max": float(traj.pressure.max()),
        "shell_scheme_comparison": shell_compare,
    }
    render_file = None
    if render:
        from .render import render_asset
        render_file = f"{asset_id}.png"
        render_asset(os.path.join(adir, render_file), base, sculpted,
                     mesh.faces, moved_ids, traj.points, asset_id, purpose)

    has_topology = bool(source.get("has_topology", True))
    release_status = "released" if has_topology else "unclaimed"
    return StrokeAsset(
        asset_id=asset_id, purpose=purpose, mesh_file=mesh_file,
        stroke_file=stroke_file, params=params.to_dict(), source=source,
        labeling="geodesic", release_status=release_status,
        base_vertices_file=base_file, sculpted_vertices_file=sculpted_file,
        reference_sets_file=sets_file, render_file=render_file,
        evidence=evidence)


def _big_reference_note(adir: str, base_file: str) -> str:
    return f"see {base_file} (vertex count exceeds inline limit)"


# --------------------------------------------------------------------------- #
# Scan-only sources: connection claim gate
# --------------------------------------------------------------------------- #
def claim_scan_connections(asset_dir: str, claimed_pairs: list[list[int]],
                           operator: str) -> dict:
    """Record an operator-authored weld table for a scan-only asset.

    Before this claim the manifest explicitly withholds every release
    criterion (``release_status="unclaimed"``). Claiming flips the asset to
    ``released`` and stores the provenance of the human connection decision.
    """
    manifest_path = os.path.join(asset_dir, PACK_MANIFEST)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(manifest_path)
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    entry = next((a for a in manifest["assets"]
                  if a["source"].get("source_kind") == "scan_points"), None)
    if entry is None:
        raise ValueError("asset directory contains no scan-only asset")
    if entry["release_status"] != "unclaimed":
        raise RuntimeError("scan asset already claimed")
    pairs = [[int(a), int(b)] for a, b in claimed_pairs]
    entry["source"]["claimed_connections"] = pairs
    entry["source"]["claimed_by"] = operator
    entry["release_status"] = "released"
    entry["evidence"]["connection_claim"] = {
        "operator": operator, "pair_count": len(pairs)}
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return entry


def load_pack(outdir: str) -> dict:
    """Load a pack manifest.

    Released assets are usable immediately; unclaimed scan assets stay listed
    with their withheld status. Accessing one of them (via
    :func:`load_asset_strokes`) is what raises -- the presence of a withheld
    asset does not block the rest of the pack.
    """
    with open(os.path.join(outdir, PACK_MANIFEST), encoding="utf-8") as fh:
        return json.load(fh)


def load_asset_strokes(outdir: str, asset_id: str) -> list[StrokeRecord]:
    """Load the stroke records of one released asset for direct kernel use."""
    manifest = load_pack(outdir)
    entry = next((a for a in manifest["assets"]
                  if a["asset_id"] == asset_id), None)
    if entry is None:
        raise KeyError(f"no asset {asset_id} in pack {outdir}")
    if entry["release_status"] != "released":
        raise PermissionError(
            f"asset {asset_id} is {entry['release_status']}: "
            "connection claim required before loading its criteria")
    return load_strokes(os.path.join(outdir, asset_id, entry["stroke_file"]))
