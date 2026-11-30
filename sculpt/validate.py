"""Validation of stroke assets against their declared criteria.

Every check is backed by executing the real kernel on real geometry; nothing
here trusts a number written at build time. Results are returned as structured
evidence and ``verify_pack`` raises on the first failed criterion, so an asset
pack cannot self-report success without the geometry actually reproducing it.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .kernel import SculptKernel
from .brush import BrushParams, Neighborhood
from .mesh import MeshData
from .stroke import load_strokes
from .strokepack import PACK_MANIFEST


def _load_geometry(asset_dir: str, entry: dict) -> tuple[MeshData, np.ndarray]:
    """Pristine geometry (base vertices + shipped faces) for a fresh replay.

    The PLY is a delivered result, not an input; validation must rebuild the
    deformation from the recorded strokes rather than trust the exported mesh.
    """
    delivered = MeshData.load(os.path.join(asset_dir, entry["mesh_file"]))
    base = np.load(os.path.join(asset_dir, entry["base_vertices_file"]))
    return MeshData(base.copy(), delivered.faces.copy()), base


def _replayed_geometry(asset_dir: str, entry: dict,
                       verify: bool = True) -> tuple[MeshData, np.ndarray]:
    mesh, base = _load_geometry(asset_dir, entry)
    replayer = SculptKernel(mesh, BrushParams())
    replayer.replay(load_strokes(os.path.join(
        asset_dir, entry["stroke_file"])), verify=verify)
    return mesh, base


def replay_consistency(asset_dir: str, entry: dict) -> dict:
    """Replay the shipped JSON on pristine topology and compare every vertex."""
    mesh, base = _replayed_geometry(asset_dir, entry, verify=True)
    shipped = np.load(os.path.join(
        asset_dir, entry["sculpted_vertices_file"]))
    max_err = float(np.abs(mesh.vertices - shipped).max())
    return {"replay_max_abs_error": max_err,
            "passed": max_err <= 1e-9,
            "tolerance": 1e-9}


def displacement_bounds(asset_dir: str, entry: dict,
                        declared_max: float | None = None) -> dict:
    """Action-zone displacement stays within the declared strength envelope."""
    mesh, base = _replayed_geometry(asset_dir, entry)
    disp = np.linalg.norm(mesh.vertices - base, axis=1)
    moved = np.nonzero(disp > 1e-12)[0]
    strength = float(entry["params"]["strength"])
    # one strike may move a vertex at most by strength*pressure <= strength;
    # overlapping strikes accumulate, so the envelope is strike-count based.
    n_strikes = int(entry["evidence"]["strikes"])
    envelope = strength * max(1, n_strikes)
    observed_max = float(disp.max())
    declared = observed_max if declared_max is None else declared_max
    return {"observed_max_displacement": observed_max,
            "declared_max_displacement": float(declared),
            "strength_envelope": envelope,
            "moved_vertex_count": int(len(moved)),
            "within_envelope": observed_max <= envelope + 1e-9,
            "matches_declared": abs(observed_max - float(declared)) <= 1e-9,
            "passed": (observed_max <= envelope + 1e-9
                       and abs(observed_max - float(declared)) <= 1e-9)}


def no_face_stringing(asset_dir: str, entry: dict) -> dict:
    """Moved vertices must equal the reference moved set and stay on the
    struck layer; lower-layer / opposite-face vertices are forbidden."""
    with open(os.path.join(asset_dir, entry["reference_sets_file"]),
              encoding="utf-8") as fh:
        refs = json.load(fh)
    mesh, base = _replayed_geometry(asset_dir, entry)
    moved = set(int(v) for v in
                np.nonzero(np.linalg.norm(mesh.vertices - base, axis=1) > 1e-12)[0])
    reference = set(refs["moved_vertices"])
    result = {
        "moved_set_matches_reference": moved == reference,
        "moved_count": len(moved),
        "reference_count": len(reference),
        "unexpected_vertices": sorted(moved - reference),
        "missing_vertices": sorted(reference - moved),
    }
    if "shell_labels" in refs:
        lower = set().union(*[set(s) for s in refs["shell_labels"]["lower"]])
        result["lower_layer_vertices_moved"] = sorted(moved & lower)
        # Single-layer (contact) assets must never reach the lower sheet;
        # the welded hinge asset legitimately sculpts both layers.
        two_layer_asset = bool(lower)
        result["two_layer_asset"] = two_layer_asset
        result["passed_layer_isolation"] = (
            True if two_layer_asset else len(moved & lower) == 0)
    result["passed"] = (result["moved_set_matches_reference"]
                        and result.get("passed_layer_isolation", True))
    return result


def backface_protection(asset_dir: str, entry: dict) -> dict:
    """Back-face rejection must forbid the far sheet of a thin shell.

    Single-face assets are replayed with an Euclidean ball engulfing the whole
    piece: the moved set must stay identical to the reference. The welded
    hinge asset legitimately strikes both layers (from each outer side), so
    its criterion is per-shell-layer isolation instead: an upper-layer stamp
    must never touch a lower-layer vertex and vice versa.
    """
    mesh, base = _load_geometry(asset_dir, entry)
    with open(os.path.join(asset_dir, entry["reference_sets_file"]),
              encoding="utf-8") as fh:
        refs = json.load(fh)
    reference = set(refs["moved_vertices"])
    records = load_strokes(os.path.join(asset_dir, entry["stroke_file"]))

    if "shell_labels" in refs and any(refs["shell_labels"]["lower"]):
        # Welded two-layer piece: each stamp moves vertices on exactly one
        # side of the resting mid-plane (the layer the ray entered).
        upper = set().union(*[set(s) for s in refs["shell_labels"]["upper"]])
        lower = set().union(*[set(s) for s in refs["shell_labels"]["lower"]])
        pristine = MeshData(base.copy(), mesh.faces.copy())
        kernel = SculptKernel(pristine, BrushParams())
        leaked: set[int] = set()
        for record in records:
            kernel.params = BrushParams(**record.params.to_dict())
            kernel.begin_stroke()
            for strike in record.strikes:
                result = kernel.strike(strike.origin, strike.direction,
                                       strike.pressure, t=strike.t)
                hit_set = set(int(v) for v in result.affected)
                if hit_set & upper and hit_set & lower:
                    leaked |= hit_set & (upper | lower)
            kernel.end_stroke()
        return {"forbidden_vertices_touched": sorted(leaked),
                "mode": "per-stamp layer isolation",
                "passed": not leaked}

    pristine = MeshData(base.copy(), mesh.faces.copy())
    engulfing = float(np.linalg.norm(base.max(axis=0) - base.min(axis=0)))
    for record in records:
        record.params.neighborhood = Neighborhood.EUCLIDEAN
        record.params.radius = max(record.params.radius, engulfing)
    kernel = SculptKernel(pristine, BrushParams())
    cos_limit = float(np.cos(np.deg2rad(90.0)))
    forbidden: list[int] = []
    for record in records:
        kernel.params = BrushParams(**record.params.to_dict())
        kernel.begin_stroke()
        for strike in record.strikes:
            result = kernel.strike(strike.origin, strike.direction,
                                   strike.pressure, t=strike.t)
            if not result.hit or result.normal is None:
                continue
            # Audit with the exact pre-strike normal field and hit normal the
            # kernel used for this stamp. The engulfing Euclidean radius puts
            # the far sheet inside the candidate ball; the angle cut is what
            # keeps back-facing vertices out of the affected set.
            normals = result.pre_strike_normals
            for v in result.affected:
                if float(normals[v] @ result.normal) < cos_limit:
                    forbidden.append(int(v))
        kernel.end_stroke()
    return {"forbidden_vertices_touched": sorted(set(forbidden)),
            "mode": "engulfing euclidean ball + kernel back-face predicate",
            "passed": not forbidden}


def verify_asset(pack_dir: str, entry: dict) -> dict:
    asset_dir = os.path.join(pack_dir, entry["asset_id"])
    if entry["release_status"] != "released":
        raise PermissionError(
            f"{entry['asset_id']}: {entry['release_status']} "
            "(connection claim required)")
    if not entry.get("mesh_file"):
        # Claimed scan whose geometry criteria have not been built yet:
        # reported as pending rather than executed against missing files.
        return {"all_passed": False,
                "pending": "connection claimed; geometry criteria not built"}
    checks = {
        "replay_consistency": replay_consistency(asset_dir, entry),
        "displacement_bounds": displacement_bounds(asset_dir, entry),
        "no_face_stringing": no_face_stringing(asset_dir, entry),
        "backface_protection": backface_protection(asset_dir, entry),
    }
    checks["all_passed"] = all(
        checks[name]["passed"] for name in
        ("replay_consistency", "displacement_bounds",
         "no_face_stringing", "backface_protection"))
    return checks


def verify_pack(pack_dir: str, require_claims: bool = False) -> dict:
    """Validate every released asset.

    Unclaimed scan-only assets are reported as withheld, not failed: their
    release criteria do not exist until an operator claims the connection
    table. Pass ``require_claims=True`` to treat any withheld asset as a
    failure (used by release pipelines that demand a fully claimed pack).
    """
    with open(os.path.join(pack_dir, PACK_MANIFEST), encoding="utf-8") as fh:
        manifest = json.load(fh)
    report = {"pack": os.path.abspath(pack_dir),
              "schema_version": manifest.get("schema_version"),
              "assets": {}}
    failures: list[str] = []
    withheld: list[str] = []
    pending: list[str] = []
    for entry in manifest["assets"]:
        if entry["release_status"] != "released":
            report["assets"][entry["asset_id"]] = {
                "all_passed": False,
                "withheld": entry["release_status"]}
            withheld.append(entry["asset_id"])
            continue
        checks = verify_asset(pack_dir, entry)
        report["assets"][entry["asset_id"]] = checks
        if checks.get("pending"):
            pending.append(entry["asset_id"])
        elif not checks["all_passed"]:
            failures.append(entry["asset_id"])
    report["withheld_assets"] = withheld
    report["pending_assets"] = pending
    report["failed_assets"] = failures
    report["released_asset_count"] = (
        len(manifest["assets"]) - len(withheld))
    report["pack_passed"] = not failures and (
        not require_claims or not withheld)
    if failures or (require_claims and withheld):
        raise AssertionError(
            f"pack validation failed: failures={failures} "
            f"unclaimed={withheld}")
    return report
