"""Tests for the replayable stroke-asset pack.

These tests rebuild a small pack from procedural base surfaces in a tmp
directory (the shipped pack under ``assets/`` is validated separately),
then exercise every contract: geodesic vs shell labeling, the hinge/contact
topology, the scan-only claim gate, displacement envelopes, replay
consistency, face-stringing detection and the GUI loader.
"""

import json
import os

import numpy as np
import pytest

from sculpt import BrushKind, BrushParams, Neighborhood, SculptKernel
from sculpt import test_meshes as tm
from sculpt.strokepack import (Trajectory, build_stroke_asset,
                               claim_scan_connections, geodesic_path,
                               geodesic_truth_labels, load_asset_strokes,
                               load_pack, nearest_vertex,
                               sample_geodesic_polyline, shell_point_labels,
                               variable_pressure)
from sculpt.validate import (backface_protection, displacement_bounds,
                             no_face_stringing, replay_consistency,
                             verify_asset, verify_pack)


# --------------------------------------------------------------------------- #
# Practice-piece topology
# --------------------------------------------------------------------------- #
def test_hinge_pair_is_one_component_contact_pair_is_two():
    piece, lm = tm.hinge_practice_piece()
    assert lm["hinged_components"] == [0]
    assert len(lm["contact_components"]) == 2
    assert piece.n_vertices > 0 and len(piece.faces) > 0


def test_hinge_geodesic_path_reaches_both_layers_through_weld():
    piece, lm = tm.hinge_practice_piece()
    n = lm["hinged_vertex_count"]
    mesh = tm.MeshData(piece.vertices[:n].copy(),
                       piece.faces[np.all(piece.faces < n, axis=1)])
    z_up, z_lo = lm["layer_z"]["hinged_upper"], lm["layer_z"]["hinged_lower"]
    start = nearest_vertex(mesh, (lm["length"] * 0.8, lm["width"] * 0.5, z_up))
    goal = nearest_vertex(mesh, (lm["length"] * 0.8, lm["width"] * 0.5, z_lo))
    path, dist = geodesic_path(mesh, start, goal)
    assert np.isfinite(dist[goal])
    # the surface path must detour through the hinge end (x approaches 0)
    assert mesh.vertices[path][:, 0].min() < lm["length"] * 0.25
    zs = mesh.vertices[path][:, 2]
    assert zs.max() > 0 and zs.min() < 0  # visits both layers


def test_contact_pair_has_no_geodesic_crossing():
    piece, lm = tm.hinge_practice_piece()
    n = lm["hinged_vertex_count"]
    contact = tm.MeshData(piece.vertices[n:].copy(),
                          piece.faces[np.all(piece.faces >= n, axis=1)] - n)
    z_up = lm["layer_z"]["contact_upper"]
    z_lo = lm["layer_z"]["contact_lower"]
    upper = nearest_vertex(contact, (2.0, 0.8, z_up))
    lower = nearest_vertex(contact, (2.0, 0.8, z_lo))
    from scipy.sparse.csgraph import dijkstra
    dist = dijkstra(contact.adjacency, directed=False, indices=upper,
                    min_only=True)
    assert not np.isfinite(dist[lower])


def test_scan_source_has_no_topology():
    scan, meta = tm.scan_points_source()
    assert len(scan.faces) == 0
    assert meta["has_topology"] is False
    topo, tmeta = tm.topology_preserved_source()
    assert len(topo.faces) > 0 and tmeta["has_topology"] is True


# --------------------------------------------------------------------------- #
# Variable-pressure trajectories carry pressure, radius and sampling time
# --------------------------------------------------------------------------- #
def test_variable_pressure_trajectory_records_pressure_and_time():
    mesh = tm.uv_sphere(n_lat=16, n_lon=20)
    pts = mesh.vertices[::20]
    traj = Trajectory.from_polyline(mesh, pts, "t", pressure_kind="pulse")
    assert len(traj.pressure) == len(pts)
    assert np.all((traj.pressure > 0) & (traj.pressure <= 1.0))
    assert traj.pressure.std() > 0.05  # genuinely varying
    assert np.allclose(np.diff(traj.times), 0.03)
    p_sine = variable_pressure(20, "sine")
    p_ramp = variable_pressure(20, "ramp")
    assert p_ramp[-1] > p_ramp[0]
    assert p_sine.min() < p_sine.max()


# --------------------------------------------------------------------------- #
# Labeling scheme comparison
# --------------------------------------------------------------------------- #
def test_geodesic_truth_vs_independent_shell_labels_on_contact_pair():
    piece, lm = tm.hinge_practice_piece()
    n = lm["hinged_vertex_count"]
    contact = tm.MeshData(piece.vertices[n:].copy(),
                          piece.faces[np.all(piece.faces >= n, axis=1)] - n)
    z = lm["layer_z"]
    layer_z = {"upper_top": z["contact_upper"],
               "lower_top": z["contact_lower"]}
    hit = np.array([[2.0, 0.8, z["contact_upper"]]])
    engulfing = float(np.linalg.norm(
        contact.vertices.max(0) - contact.vertices.min(0)))
    geo = geodesic_truth_labels(contact, hit, radius=0.3)
    shell = shell_point_labels(contact, hit, layer_z,
                               radius=max(0.3, engulfing))
    # geodesic truth stays inside the struck component
    geo_union = set().union(*[set(s) for s in geo])
    mid = 0.5 * (z["contact_upper"] + z["contact_lower"])
    assert all(contact.vertices[v, 2] > mid for v in geo_union)
    # the shell scheme independently flags lower-layer points as "in ball",
    # demonstrating why it cannot be the release truth across a gap
    assert len(shell["lower"][0]) > 0
    assert geo_union.isdisjoint(set(shell["lower"][0]))


# --------------------------------------------------------------------------- #
# Build a small pack and enforce every contract
# --------------------------------------------------------------------------- #
def _build_crease_asset(tmp_path, asset_id="crease_test"):
    mesh, lm = tm.sharp_crease_sheet()
    base = mesh.vertices.copy()
    pts = np.array([[0.6, lm["crease_y"], lm["crease_rise"]],
                    [2.0, lm["crease_y"], lm["crease_rise"]],
                    [3.4, lm["crease_y"], lm["crease_rise"]]])
    ids = [nearest_vertex(mesh, p) for p in pts]
    poly = sample_geodesic_polyline(mesh, ids, spacing=0.25)
    traj = Trajectory.from_polyline(mesh, poly, asset_id, "pulse")
    params = BrushParams(radius=0.3, strength=0.1)
    entry = build_stroke_asset(
        str(tmp_path), asset_id, "incise", mesh, params, traj,
        {"builder": "sharp_crease_sheet", "has_topology": True},
        render=False).to_dict()
    return entry, base, mesh.faces


def test_built_asset_is_directly_loadable_by_v1_kernel(tmp_path):
    entry, base, faces = _build_crease_asset(tmp_path)
    adir = tmp_path / entry["asset_id"]
    # the stroke JSON uses the original on-disk schema
    payload = json.load(open(adir / entry["stroke_file"]))
    strike0 = payload["strokes"][0]["strikes"][0]
    assert {"origin", "direction", "pressure", "affected_vertices",
            "displacement_norm"}.issubset(strike0)
    assert "t" in strike0 and "radius" in strike0  # new optional fields
    # a pristine kernel loads and verifies it with the v1 stroke API alone
    from sculpt.stroke import load_strokes
    fresh = tm.MeshData(base.copy(), faces.copy())
    kernel = SculptKernel(fresh, BrushParams())
    kernel.replay(
        load_strokes(str(adir / entry["stroke_file"])), verify=True)
    shipped = np.load(adir / entry["sculpted_vertices_file"])
    assert np.allclose(fresh.vertices, shipped, atol=1e-10)


def test_replay_consistency_and_displacement_envelope(tmp_path):
    entry, _, _ = _build_crease_asset(tmp_path)
    adir = str(tmp_path / entry["asset_id"])
    rc = replay_consistency(adir, entry)
    assert rc["passed"] and rc["replay_max_abs_error"] <= 1e-9
    db = displacement_bounds(adir, entry)
    assert db["passed"]
    assert db["observed_max_displacement"] <= db["strength_envelope"] + 1e-9
    assert db["moved_vertex_count"] > 0


def test_no_face_stringing_matches_reference_set(tmp_path):
    entry, _, _ = _build_crease_asset(tmp_path)
    result = no_face_stringing(
        str(tmp_path / entry["asset_id"]), entry)
    assert result["passed"]
    assert result["moved_set_matches_reference"]
    assert not result["unexpected_vertices"]


def test_backface_protection_rejects_far_sheet(tmp_path):
    piece, lm = tm.hinge_practice_piece()
    n = lm["hinged_vertex_count"]
    contact = tm.MeshData(piece.vertices[n:].copy(),
                          piece.faces[np.all(piece.faces >= n, axis=1)] - n)
    z = lm["layer_z"]
    x = np.linspace(0.6, 3.4, 8)
    pts = np.column_stack([x, np.full_like(x, lm["width"] * 0.5),
                           np.full_like(x, z["contact_upper"])])
    traj = Trajectory.from_polyline(contact, pts, "contact", "sine")
    entry = build_stroke_asset(
        str(tmp_path), "contact_test", "raise", contact,
        BrushParams(radius=0.28, strength=0.09), traj,
        {"builder": "hinge_practice_piece", "has_topology": True},
        layer_z={"upper_top": z["contact_upper"],
                 "lower_top": z["contact_lower"]},
        render=False).to_dict()
    report = backface_protection(str(tmp_path / "contact_test"), entry)
    assert report["passed"]
    assert not report["forbidden_vertices_touched"]


def test_pack_level_verify_and_withheld_scan(tmp_path):
    # assemble a minimal pack directory: one released asset + one scan stub
    entry, _, _ = _build_crease_asset(tmp_path, "released_one")
    scan_dir = tmp_path / "scan_unclaimed"
    scan_dir.mkdir()
    scan, meta = tm.scan_points_source()
    np.save(scan_dir / "scan-points.npy", scan.vertices)
    scan_entry = {"asset_id": "scan_unclaimed", "purpose": "incise",
                  "mesh_file": None, "stroke_file": None, "params": None,
                  "source": {"builder": "scan_points_source", **meta},
                  "labeling": "withheld", "release_status": "unclaimed",
                  "base_vertices_file": "scan-points.npy",
                  "sculpted_vertices_file": None,
                  "reference_sets_file": None, "render_file": None,
                  "evidence": {"reason": "withheld"}}
    manifest = {"schema_version": 1, "assets": [entry, scan_entry]}
    with open(tmp_path / "manifest.json", "w") as fh:
        json.dump(manifest, fh)

    report = verify_pack(str(tmp_path))
    assert report["pack_passed"]
    assert report["withheld_assets"] == ["scan_unclaimed"]
    assert report["assets"]["released_one"]["all_passed"]

    # the unclaimed asset cannot be loaded for release criteria
    with pytest.raises(PermissionError):
        load_asset_strokes(str(tmp_path), "scan_unclaimed")

    # after an operator claims connections, the status flips and the pack no
    # longer reports any withheld assets (release criteria can now be issued)
    claim_scan_connections(str(tmp_path), [[0, 5], [5, 9]], "maker@studio")
    claimed = load_pack(str(tmp_path))
    scan_after = next(a for a in claimed["assets"]
                      if a["asset_id"] == "scan_unclaimed")
    assert scan_after["release_status"] == "released"
    assert scan_after["source"]["claimed_by"] == "maker@studio"
    strict = verify_pack(str(tmp_path), require_claims=True)
    assert not strict["withheld_assets"]
    assert strict["pack_passed"]
    assert strict["assets"]["released_one"]["all_passed"]


def test_stroke_files_store_pressure_radius_and_sampling_time(tmp_path):
    entry, _, _ = _build_crease_asset(tmp_path)
    payload = json.load(
        open(tmp_path / entry["asset_id"] / entry["stroke_file"]))
    strikes = payload["strokes"][0]["strikes"]
    assert len(strikes) > 1
    ts = [s["t"] for s in strikes]
    assert ts == sorted(ts) and ts[0] == 0.0
    assert all(s["radius"] == pytest.approx(entry["params"]["radius"])
               for s in strikes)
    pressures = [s["pressure"] for s in strikes]
    assert min(pressures) < max(pressures)  # variable pressure preserved


def test_effect_render_is_written_when_enabled(tmp_path):
    mesh, lm = tm.sharp_crease_sheet()
    pts = np.array([[1.0, lm["crease_y"], lm["crease_rise"]],
                    [3.0, lm["crease_y"], lm["crease_rise"]]])
    traj = Trajectory.from_polyline(mesh, pts, "render_test", "sine")
    entry = build_stroke_asset(
        str(tmp_path), "render_test", "incise", mesh,
        BrushParams(radius=0.3, strength=0.1), traj,
        {"builder": "sharp_crease_sheet", "has_topology": True},
        render=True).to_dict()
    png = tmp_path / "render_test" / entry["render_file"]
    assert png.is_file() and png.stat().st_size > 1000


def test_hinge_perturbation_replay_presses_only_connected_layers(tmp_path):
    """Nudge the welded hinge, replay the stroke: every pressed vertex is on
    the hinged component and each stamp stays within one shell layer; the
    un-welded contact pair is never touched."""
    from sculpt.build_pack import build_pack, hinge_perturbation_replay
    pack = str(tmp_path / "pack")
    build_pack(pack, render=False)
    result = hinge_perturbation_replay(pack, delta=0.02)
    assert result["pressed_count"] > 0
    assert result["replay_hit_every_stamp"]
    evidence = tmp_path / "pack" / "hinge_through_carve" / "hinge-perturbation.json"
    assert json.load(open(evidence))["pressed_count"] == result["pressed_count"]
    # all pressed vertices belong to the hinged (welded) component, never
    # to the separate contact shells
    piece, lm = tm.hinge_practice_piece()
    n_hinged = lm["hinged_vertex_count"]
    assert all(v < n_hinged for v in result["vertices_pressed_by_tip"])
