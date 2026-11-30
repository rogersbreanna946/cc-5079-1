"""Sculpting kernel.

Selection pipeline for every brush stamp:
  1. ray cast against the real surface -> hit face / point / normal
  2. restrict to the connected component of the hit face
  3. geodesic (surface) or Euclidean neighborhood inside the declared radius
  4. back-face rejection: vertices facing away from the hit normal are removed,
     so a screen-space circle can never drag the far side of a thin shell.

All displacement deltas for a strike are computed from one consistent
pre-strike normal field, then applied in one batch; ordering of vertex
indices never affects the result, so continuous input cannot pick up random
deflection from per-vertex normal update order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .brush import BrushParams, BrushKind, Neighborhood
from .mesh import MeshData, RayHit
from .stroke import StrokeRecord, Strike, save_strokes, load_strokes

MAX_UNDO = 30


@dataclass
class StrikeResult:
    hit: bool
    affected: np.ndarray
    displacement_norm: float
    point: np.ndarray | None = None
    normal: np.ndarray | None = None
    pre_strike_normals: np.ndarray | None = None


class SculptKernel:
    def __init__(self, mesh: MeshData, params: BrushParams | None = None):
        self.mesh = mesh
        self.params = params or BrushParams()
        self.records: list[StrokeRecord] = []
        self._active: StrokeRecord | None = None
        self._undo: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []

    # ------------------------------------------------------------------ #
    # Stroke lifecycle
    # ------------------------------------------------------------------ #
    def begin_stroke(self) -> None:
        if self._active is not None:
            self.end_stroke()
        self._undo.append(self.mesh.vertices.copy())
        if len(self._undo) > MAX_UNDO:
            self._undo.pop(0)
        self._redo.clear()
        self._active = StrokeRecord(params=self._snapshot_params())

    def end_stroke(self) -> StrokeRecord | None:
        record = self._active
        self._active = None
        if record is not None and record.strikes:
            self.records.append(record)
            return record
        return None

    def _snapshot_params(self) -> BrushParams:
        p = self.params
        return BrushParams(kind=p.kind, radius=p.radius, strength=p.strength,
                           falloff=p.falloff, neighborhood=p.neighborhood,
                           direction_sign=p.direction_sign,
                           backface_angle_deg=p.backface_angle_deg)

    # ------------------------------------------------------------------ #
    # Candidate selection
    # ------------------------------------------------------------------ #
    def _candidates(self, hit: RayHit) -> np.ndarray:
        mesh = self.mesh
        p = self.params
        face_verts = mesh.faces[hit.face_id]
        hit_component = mesh.components[face_verts[0]]

        if p.neighborhood is Neighborhood.GEODESIC:
            cand = mesh.geodesic_vertices(face_verts, p.radius)
        else:
            cand = mesh.vertices_in_ball(hit.point, p.radius)
            if cand.size == 0:
                cand = face_verts.copy()

        # Disconnected but nearby parts must never be sculpted together.
        cand = cand[mesh.components[cand] == hit_component]

        # Back-face rejection against the orientation of the struck surface.
        vn = mesh.vertex_normals()
        cos_limit = np.cos(np.deg2rad(p.backface_angle_deg))
        facing = vn[cand] @ hit.normal
        cand = cand[facing >= cos_limit]
        if cand.size == 0:  # degenerate configuration: keep the hit face itself
            cand = face_verts.copy()
        return cand

    # ------------------------------------------------------------------ #
    # Brush stamps
    # ------------------------------------------------------------------ #
    def strike(self, origin: np.ndarray, direction: np.ndarray,
               pressure: float = 1.0, t: float | None = None) -> StrikeResult:
        """Apply one stamp. Must be wrapped in begin/end_stroke when recording."""
        self.params.validate()
        pressure = float(np.clip(pressure, 0.0, 1.0))
        if t is None:
            t = 0.0 if self._active is None else float(len(self._active.strikes))
        hit = self.mesh.ray_cast(origin, direction)
        if not hit.hit:
            return StrikeResult(False, np.empty(0, dtype=np.int64), 0.0)

        cand = self._candidates(hit)
        p = self.params
        # One consistent normal field for the whole stamp (order-independent).
        normals = self.mesh.vertex_normals()
        distances = np.linalg.norm(self.mesh.vertices[cand] - hit.point, axis=1)
        weights = p.falloff_weights(distances)

        if p.kind is BrushKind.PULL_PUSH:
            deltas = self._pull_push_delta(cand, weights, normals, pressure)
        else:
            deltas = self._smooth_delta(cand, weights, pressure)

        # Single batched commit: geometry changes once per strike.
        self.mesh.vertices[cand] += deltas
        self.mesh.mark_geometry_changed()
        disp_norm = float(np.linalg.norm(deltas))

        if self._active is not None:
            self._active.strikes.append(Strike(
                origin=np.asarray(origin, dtype=np.float64).tolist(),
                direction=np.asarray(direction, dtype=np.float64).tolist(),
                pressure=pressure,
                affected_vertices=[int(v) for v in cand],
                displacement_norm=disp_norm,
                t=float(t), radius=float(p.radius)))
        return StrikeResult(True, cand, disp_norm, point=hit.point.copy(),
                            normal=hit.normal.copy(),
                            pre_strike_normals=normals.copy())

    def _pull_push_delta(self, cand, weights, normals, pressure):
        p = self.params
        magnitude = p.direction_sign * p.strength * pressure * weights
        return normals[cand] * magnitude[:, None]

    def _smooth_delta(self, cand, weights, pressure):
        """Explicit Laplacian relaxation toward the edge-neighborhood centroid."""
        mesh = self.mesh
        adj = mesh.adjacency.tocsr()
        indptr, indices, edge_data = adj.indptr, adj.indices, adj.data
        verts = mesh.vertices
        deltas = np.zeros((len(cand), 3), dtype=np.float64)
        p = self.params
        for row, v in enumerate(cand):
            s, e = indptr[v], indptr[v + 1]
            neighbors = indices[s:e]
            if neighbors.size == 0:
                continue
            edge_w = np.asarray(edge_data[s:e], dtype=np.float64)
            inv = 1.0 / np.maximum(edge_w, 1e-12)
            inv /= inv.sum()
            centroid = (verts[neighbors] * inv[:, None]).sum(axis=0)
            deltas[row] = (centroid - verts[v]) * p.strength * pressure * weights[row]
        return deltas

    # ------------------------------------------------------------------ #
    # Undo / redo operate on real geometry, not visual state
    # ------------------------------------------------------------------ #
    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.mesh.vertices.copy())
        self.mesh.vertices = self._undo.pop()
        self.mesh.mark_geometry_changed()
        if self.records:
            self.records.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.mesh.vertices.copy())
        self.mesh.vertices = self._redo.pop()
        self.mesh.mark_geometry_changed()
        return True

    # ------------------------------------------------------------------ #
    # Deterministic replay from recorded rays and parameters
    # ------------------------------------------------------------------ #
    def replay(self, records: list[StrokeRecord], verify: bool = True) -> None:
        for record in records:
            self.params = BrushParams(**record.params.to_dict())
            self.begin_stroke()
            for s in record.strikes:
                result = self.strike(s.origin, s.direction, s.pressure, t=s.t)
                if verify:
                    got = set(int(v) for v in result.affected)
                    want = set(s.affected_vertices)
                    if got != want:
                        raise RuntimeError(
                            "replay mismatch: affected vertex set differs "
                            f"(got {len(got)}, recorded {len(want)})")
                    if abs(result.displacement_norm - s.displacement_norm) > 1e-7:
                        raise RuntimeError(
                            "replay mismatch: displacement norm "
                            f"{result.displacement_norm} != {s.displacement_norm}")
            self.end_stroke()

    def save_strokes(self, path: str, meta: dict | None = None) -> None:
        save_strokes(path, self.records, meta)

    @staticmethod
    def load_strokes(path: str) -> list[StrokeRecord]:
        return load_strokes(path)
