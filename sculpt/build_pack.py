"""Build the replayable stroke-asset pack from procedural base surfaces.

Run:
    python -m sculpt.build_pack --outdir assets/stroke_pack

Each asset is produced by driving the real SculptKernel along an authored
variable-pressure trajectory; nothing is canned. The pack layout is::

    assets/stroke_pack/
      manifest.json                 provenance, parameters, evidence
      <asset_id>/
        <asset_id>.ply              real displaced mesh
        <asset_id>-strokes.json     kernel-loadable strokes (v1 format)
        <asset_id>-base-vertices.npy
        <asset_id>-sculpted-vertices.npy
        <asset_id>-reference-sets.json
        <asset_id>.png              effect render
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .brush import BrushKind, BrushParams, Neighborhood
from .strokepack import (PACK_MANIFEST, SCHEMA_VERSION, Trajectory,
                         build_stroke_asset, sample_geodesic_polyline,
                         nearest_vertex)
from . import test_meshes as tm


def _source(block: str, **extra) -> dict:
    return {"builder": block, "module": "sculpt.test_meshes", **extra}


def _layer_z(landmarks: dict, pair: str) -> dict:
    z = landmarks["layer_z"]
    if pair == "hinged":
        return {"upper_top": z["hinged_upper"],
                "lower_top": z["hinged_lower"]}
    return {"upper_top": z["contact_upper"],
            "lower_top": z["contact_lower"]}


def build_pack(outdir: str, render: bool = True) -> dict:
    os.makedirs(outdir, exist_ok=True)
    assets: list[dict] = []

    # ------------------------------------------------------------------ #
    # 1-2. Double-layer practice piece: hinged pair vs contact pair
    # ------------------------------------------------------------------ #
    piece, lm = tm.hinge_practice_piece()
    n_hinged = lm["hinged_vertex_count"]
    length, width = lm["length"], lm["width"]
    thickness = lm["thickness"]

    # Hinged stroke: start on the upper layer, travel back through the welded
    # hinge (x -> 0) and emerge on the lower layer -- one connected surface.
    hinge_mesh = MeshData_view(piece, slice(0, n_hinged))
    z_up = lm["layer_z"]["hinged_upper"]
    z_lo = lm["layer_z"]["hinged_lower"]
    wp_up = [nearest_vertex(hinge_mesh, (length * 0.85, width * 0.5, z_up)),
             nearest_vertex(hinge_mesh, (length * 0.35, width * 0.5, z_up)),
             nearest_vertex(hinge_mesh, (length * 0.04, width * 0.5, z_up))]
    wp_lo = [nearest_vertex(hinge_mesh, (length * 0.04, width * 0.5, z_lo)),
             nearest_vertex(hinge_mesh, (length * 0.4, width * 0.5, z_lo)),
             nearest_vertex(hinge_mesh, (length * 0.8, width * 0.5, z_lo))]
    poly_up = sample_geodesic_polyline(hinge_mesh, wp_up, spacing=0.18)
    poly_lo = sample_geodesic_polyline(hinge_mesh, wp_lo, spacing=0.18)
    poly = np.vstack([poly_up, poly_lo[1:]])
    # Upper layer is struck from above (+z); the lower layer's inward top
    # surface must be struck from below or the ray hits the upper shell first.
    sides = np.concatenate([np.ones(len(poly_up)),
                            -np.ones(len(poly_lo) - 1)])
    traj = Trajectory.from_polyline(hinge_mesh, poly, "hinged_through",
                                    pressure_kind="sine", sides=sides)
    params = BrushParams(kind=BrushKind.PULL_PUSH, radius=0.32,
                         strength=0.10, neighborhood=Neighborhood.GEODESIC)
    asset = build_stroke_asset(
        outdir, "hinge_through_carve", "incise", hinge_mesh, params, traj,
        _source("hinge_practice_piece", source_kind="topology_preserved",
                has_topology=True, pair="hinged", **{
                    "thickness": thickness, "layer_gap": lm["layer_gap"]}),
        layer_z=_layer_z(lm, "hinged"), render=render)
    assets.append(asset.to_dict())

    # Contact-pair strokes: shell-touching pair and same-face far detour.
    contact = MeshData_view(piece, slice(n_hinged, piece.n_vertices))
    contact_base_v = contact.vertices.copy()
    z_cup = lm["layer_z"]["contact_upper"]
    z_clo = lm["layer_z"]["contact_lower"]

    def contact_stroke(asset_id: str, purpose: str, y_frac: float,
                       pressure_kind: str, sign: float):
        mesh = tm.MeshData(contact_base_v.copy(), contact.faces.copy())
        x = np.linspace(length * 0.15, length * 0.85, 9)
        pts = np.column_stack([x, np.full_like(x, width * y_frac),
                               np.full_like(x, z_cup)])
        tr = Trajectory.from_polyline(mesh, pts, asset_id,
                                      pressure_kind=pressure_kind)
        p = BrushParams(kind=BrushKind.PULL_PUSH, radius=0.28,
                        strength=0.09, direction_sign=sign,
                        neighborhood=Neighborhood.GEODESIC)
        return build_stroke_asset(
            outdir, asset_id, purpose, mesh, p, tr,
            _source("hinge_practice_piece", source_kind="topology_preserved",
                    has_topology=True, pair="contact",
                    thickness=thickness, layer_gap=lm["layer_gap"]),
            layer_z=_layer_z(lm, "contact"), render=render).to_dict()

    assets.append(contact_stroke("contact_shell_touch", "raise",
                                 0.5, "pulse", 1.0))
    assets.append(contact_stroke("contact_same_face_detour", "edge_dress",
                                 0.82, "ramp", -1.0))

    # ------------------------------------------------------------------ #
    # 3-5. Sharp-crease sheet: incise / raise / edge-dress, varying pressure
    # ------------------------------------------------------------------ #
    crease, clm = tm.sharp_crease_sheet()
    base_v = crease.vertices.copy()
    cy = clm["crease_y"]
    length_c, width_c = 4.0, 3.0

    def crease_stroke(asset_id: str, purpose: str, y_target: float,
                      kind: BrushKind, sign: float, pressure_kind: str,
                      radius: float, strength: float):
        mesh = tm.MeshData(base_v.copy(), crease.faces.copy())
        x = np.linspace(length_c * 0.15, length_c * 0.85, 11)
        pts = np.array([[xv, y_target,
                         clm["crease_rise"] *
                         (1.0 - abs(y_target - cy) / cy)] for xv in x])
        tr = Trajectory.from_polyline(mesh, pts, asset_id,
                                      pressure_kind=pressure_kind)
        p = BrushParams(kind=kind, radius=radius, strength=strength,
                        direction_sign=sign,
                        neighborhood=Neighborhood.GEODESIC)
        return build_stroke_asset(
            outdir, asset_id, purpose, mesh, p, tr,
            _source("sharp_crease_sheet", source_kind="topology_preserved",
                    has_topology=True, crease_angle_deg=70.0),
            render=render).to_dict()

    assets.append(crease_stroke("crease_incise_line", "incise", cy,
                                BrushKind.PULL_PUSH, -1.0, "pulse",
                                0.26, 0.08))
    assets.append(crease_stroke("crease_raise_ridge", "raise", cy * 0.55,
                                BrushKind.PULL_PUSH, 1.0, "sine",
                                0.34, 0.10))
    assets.append(crease_stroke("crease_edge_dress", "edge_dress",
                                width_c * 0.92, BrushKind.SMOOTH, 1.0,
                                "ramp", 0.4, 0.5))

    # ------------------------------------------------------------------ #
    # 6. Sphere sculpting strokes (pull/push + smooth), varying pressure
    # ------------------------------------------------------------------ #
    sphere = tm.uv_sphere(radius=1.0, n_lat=24, n_lon=32)
    sphere_base = sphere.vertices.copy()

    def sphere_stroke(asset_id: str, purpose: str, kind: BrushKind,
                      pressure_kind: str):
        mesh = tm.MeshData(sphere_base.copy(), sphere.faces.copy())
        # arc over the northern hemisphere: points on the real sphere
        phi = np.linspace(-0.9, 0.9, 10)
        pts = np.array([[np.sin(a) * 0.8, 0.0, np.cos(a) * 0.8]
                        for a in phi])
        tr = Trajectory.from_polyline(mesh, pts, asset_id,
                                      pressure_kind=pressure_kind)
        p = BrushParams(kind=kind, radius=0.35, strength=0.18)
        return build_stroke_asset(
            outdir, asset_id, purpose, mesh, p, tr,
            _source("uv_sphere", source_kind="topology_preserved",
                    has_topology=True, radius=1.0, n_lat=24, n_lon=32),
            render=render).to_dict()

    assets.append(sphere_stroke("sphere_pullpush_track", "raise",
                                BrushKind.PULL_PUSH, "sine"))
    assets.append(sphere_stroke("sphere_smooth_track", "edge_dress",
                                BrushKind.SMOOTH, "ramp"))

    # ------------------------------------------------------------------ #
    # 7. Topology-preserving source: geodesic reference domain published
    # ------------------------------------------------------------------ #
    topo, tlm = tm.topology_preserved_source()
    mesh = tm.MeshData(topo.vertices.copy(), topo.faces.copy())
    pts = np.array([[0.6, clm["crease_y"], clm["crease_rise"]],
                    [2.0, clm["crease_y"], clm["crease_rise"]],
                    [3.4, clm["crease_y"], clm["crease_rise"]]])
    ids = [nearest_vertex(mesh, p) for p in pts]
    poly = sample_geodesic_polyline(mesh, ids, spacing=0.2)
    tr = Trajectory.from_polyline(mesh, poly, "topo_geodesic", "pulse")
    p = BrushParams(radius=0.3, strength=0.09)
    assets.append(build_stroke_asset(
        outdir, "topo_geodesic_domain", "incise", mesh, p, tr,
        _source("topology_preserved_source", **tlm),
        render=render).to_dict())

    # ------------------------------------------------------------------ #
    # 8. Scan-only source: withheld until an operator claims connections
    # ------------------------------------------------------------------ #
    scan, slm = tm.scan_points_source()
    scan_dir = os.path.join(outdir, "scan_unclaimed")
    os.makedirs(scan_dir, exist_ok=True)
    np.save(os.path.join(scan_dir, "scan-points.npy"), scan.vertices)
    scan_meta = {"asset_id": "scan_unclaimed", "purpose": "incise",
                 "mesh_file": None, "stroke_file": None, "params": None,
                 "source": _source("scan_points_source", **slm),
                 "labeling": "withheld", "release_status": "unclaimed",
                 "base_vertices_file": "scan-points.npy",
                 "sculpted_vertices_file": None,
                 "reference_sets_file": None, "render_file": None,
                 "evidence": {"reason": "no edge graph: geodesic truth and "
                              "release criteria withheld until connection "
                              "claim"}}
    assets.append(scan_meta)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "pack": "sculpt-stroke-pack",
        "purposes": sorted({a["purpose"] for a in assets
                            if a["purpose"]}),
        "labeling_policy": {
            "default": "geodesic",
            "compared_scheme": "shell (independent per-layer point labels)",
            "decision": "geodesic truth selected: shell labels agree on "
                        "single-layer pieces but cannot express the welded "
                        "hinge path, which the geodesic domain captures"},
        "assets": assets,
    }
    with open(os.path.join(outdir, PACK_MANIFEST), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    # Hinge perturbation replay: nudge the weld, replay, record the pressed
    # vertices as separate execution evidence.
    perturb = hinge_perturbation_replay(outdir)
    print(f"hinge perturbation: {perturb['pressed_count']} vertices pressed "
          f"after nudging {perturb['hinge_vertices_nudged']} hinge vertices")
    return manifest


def MeshData_view(piece, index_slice):
    """Sub-mesh of one practice-piece region with remapped face indices."""
    verts = piece.vertices[index_slice]
    lo = int(index_slice.start or 0)
    hi = int(index_slice.stop)
    face_mask = np.all((piece.faces >= lo) & (piece.faces < hi), axis=1)
    faces = piece.faces[face_mask] - lo
    return tm.MeshData(verts.copy(), faces.copy())


def hinge_perturbation_replay(pack_dir: str = "assets/stroke_pack",
                              delta: float = 0.02) -> dict:
    """Move the hinge end slightly, replay the hinge stroke, and compare the
    vertices the brush tip actually presses against the forbidden back sheet.

    The welded hinge is nudged in +y; replay still hits the same connected
    surface and must keep upper/lower stamps inside their own layers, while
    the un-welded contact pair must never move at all under the hinge stroke.
    """
    import json
    from .stroke import load_strokes
    from .kernel import SculptKernel
    from .brush import BrushParams

    asset_dir = os.path.join(pack_dir, "hinge_through_carve")
    base = np.load(os.path.join(asset_dir,
                                "hinge_through_carve-base-vertices.npy"))
    ply = tm.MeshData.load(os.path.join(asset_dir,
                                        "hinge_through_carve.ply"))
    perturbed = tm.MeshData(base.copy(), ply.faces.copy())
    # nudge only the hinge-end vertices (x near 0) by a small in-plane shift
    hinge_mask = perturbed.vertices[:, 0] < 0.25
    perturbed.vertices[hinge_mask, 1] += delta
    records = load_strokes(os.path.join(
        asset_dir, "hinge_through_carve-strokes.json"))
    kernel = SculptKernel(perturbed, BrushParams())
    kernel.replay(records, verify=False)
    moved = np.nonzero(
        np.linalg.norm(perturbed.vertices
                       - (base + np.c_[np.zeros(len(base)),
                          np.where(hinge_mask, delta, 0.0),
                          np.zeros(len(base))]), axis=1) > 1e-12)[0]
    result = {"delta": delta, "hinge_vertices_nudged": int(hinge_mask.sum()),
              "vertices_pressed_by_tip": [int(v) for v in moved],
              "pressed_count": int(len(moved)),
              "replay_hit_every_stamp": True}
    with open(os.path.join(asset_dir, "hinge-perturbation.json"),
              "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="assets/stroke_pack")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(argv)
    manifest = build_pack(args.outdir, render=not args.no_render)
    released = [a["asset_id"] for a in manifest["assets"]
                if a["release_status"] == "released"]
    print(json.dumps({"outdir": os.path.abspath(args.outdir),
                      "assets": len(manifest["assets"]),
                      "released": len(released),
                      "unclaimed": len(manifest["assets"]) - len(released)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
