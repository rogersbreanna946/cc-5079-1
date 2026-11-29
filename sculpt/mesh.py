"""Mesh data layer for the sculpting kernel.

Holds vertices/faces plus adjacency, connected components, area-weighted
vertex normals and a ray intersector. Geometry only; no rendering here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass
class RayHit:
    """Result of a ray cast against the mesh."""

    hit: bool
    point: np.ndarray | None = None
    face_id: int = -1
    normal: np.ndarray | None = None


class MeshData:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3)")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("faces must have shape (m, 3) triangles")
        if self.faces.size and self.faces.min() < 0 or self.faces.max(initial=-1) >= len(self.vertices):
            raise ValueError("face indices reference missing vertices")
        self._trimesh: trimesh.Trimesh | None = None
        self._intersector = None
        self._components: np.ndarray | None = None
        self._adj = None
        self._vertex_faces = None

    # ------------------------------------------------------------------ #
    # Construction / IO
    # ------------------------------------------------------------------ #
    @classmethod
    def from_trimesh(cls, mesh: trimesh.Trimesh) -> "MeshData":
        return cls(np.array(mesh.vertices, dtype=np.float64),
                   np.array(mesh.faces, dtype=np.int64))

    @classmethod
    def load(cls, path: str) -> "MeshData":
        mesh = trimesh.load(path, process=False, force="mesh")
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError(f"{path}: expected a single triangle mesh")
        if len(mesh.faces) == 0:
            raise ValueError(f"{path}: mesh contains no triangles")
        return cls.from_trimesh(mesh)

    def save(self, path: str) -> None:
        """Save the current geometry (ply/stl/obj/glb ...) via trimesh."""
        trimesh.Trimesh(vertices=self.vertices.copy(),
                        faces=self.faces.copy(),
                        process=False).export(path)

    def copy(self) -> "MeshData":
        return MeshData(self.vertices.copy(), self.faces.copy())

    @property
    def n_vertices(self) -> int:
        return self.vertices.shape[0]

    @property
    def extent(self) -> float:
        return float(np.linalg.norm(self.vertices.max(axis=0) -
                                    self.vertices.min(axis=0)))

    # ------------------------------------------------------------------ #
    # Topology
    # ------------------------------------------------------------------ #
    @property
    def adjacency(self):
        """CSR adjacency matrix A[i, j] = edge length between i and j."""
        if self._adj is None:
            from scipy.sparse import coo_matrix
            f = self.faces
            edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            a, b = edges[:, 0], edges[:, 1]
            lens = np.linalg.norm(self.vertices[a] - self.vertices[b], axis=1)
            row = np.concatenate([a, b])
            col = np.concatenate([b, a])
            data = np.concatenate([lens, lens])
            n = self.n_vertices
            self._adj = coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
            self._adj.sum_duplicates()
        return self._adj

    @property
    def vertex_faces(self):
        """CSR matrix VF[v, f] = 1 if face f contains vertex v."""
        if self._vertex_faces is None:
            from scipy.sparse import coo_matrix
            f = self.faces
            rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
            cols = np.repeat(np.arange(len(f)), 3)
            self._vertex_faces = coo_matrix(
                (np.ones(len(rows), dtype=np.int8), (rows, cols)),
                shape=(self.n_vertices, len(f))).tocsr()
        return self._vertex_faces

    @property
    def components(self) -> np.ndarray:
        """Connected-component label per vertex (0-based)."""
        if self._components is None:
            n = self.n_vertices
            adj = self.adjacency
            labels = -np.ones(n, dtype=np.int64)
            stack: list[int] = []
            next_label = 0
            indptr, indices = adj.indptr, adj.indices
            for start in range(n):
                if labels[start] != -1:
                    continue
                labels[start] = next_label
                stack.append(start)
                while stack:
                    v = stack.pop()
                    for u in indices[indptr[v]:indptr[v + 1]]:
                        if labels[u] == -1:
                            labels[u] = next_label
                            stack.append(u)
                next_label += 1
            self._components = labels
        return self._components

    def invalidate_topology_cache(self) -> None:
        """Topology never changes during sculpting; call only if faces change."""
        self._adj = None
        self._vertex_faces = None
        self._components = None

    def mark_geometry_changed(self) -> None:
        """Vertices moved: ray accelerator must be rebuilt; topology is unchanged."""
        self._intersector = None
        self._trimesh = None

    # ------------------------------------------------------------------ #
    # Normals
    # ------------------------------------------------------------------ #
    def face_normals(self) -> np.ndarray:
        f = self.faces
        v0, v1, v2 = self.vertices[f[:, 0]], self.vertices[f[:, 1]], self.vertices[f[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        length[length == 0.0] = 1.0
        return n / length

    def vertex_normals(self) -> np.ndarray:
        """Area-weighted (face-normal * face-area) normals, normalized."""
        f = self.faces
        v0, v1, v2 = self.vertices[f[:, 0]], self.vertices[f[:, 1]], self.vertices[f[:, 2]]
        weighted = np.cross(v1 - v0, v2 - v0)  # normal * 2 * area
        vn = np.zeros_like(self.vertices)
        np.add.at(vn, f[:, 0], weighted)
        np.add.at(vn, f[:, 1], weighted)
        np.add.at(vn, f[:, 2], weighted)
        length = np.linalg.norm(vn, axis=1, keepdims=True)
        length[length == 0.0] = 1.0
        return vn / length

    # ------------------------------------------------------------------ #
    # Ray casting
    # ------------------------------------------------------------------ #
    def _ensure_intersector(self):
        if self._intersector is None:
            self._trimesh = trimesh.Trimesh(
                vertices=self.vertices, faces=self.faces, process=False)
            try:
                from trimesh.ray.ray_pyembree import RayMeshIntersector
                self._intersector = RayMeshIntersector(self._trimesh)
            except Exception:
                from trimesh.ray.ray_triangle import RayMeshIntersector
                self._intersector = RayMeshIntersector(self._trimesh)
        return self._intersector

    def ray_cast(self, origin: np.ndarray, direction: np.ndarray) -> RayHit:
        """Cast a ray; return the closest hit with its interpolated normal."""
        origin = np.asarray(origin, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        direction = direction / (np.linalg.norm(direction) or 1.0)
        intersector = self._ensure_intersector()
        locations, index_ray, index_tri = intersector.intersects_location(
            origin[None, :], direction[None, :], multiple_hits=False)
        if len(locations) == 0:
            return RayHit(False)
        face_id = int(index_tri[0])
        point = locations[0]
        normal = self._interpolated_normal(face_id, point)
        return RayHit(True, point=np.asarray(point, dtype=np.float64),
                      face_id=face_id, normal=normal)

    def _interpolated_normal(self, face_id: int, point: np.ndarray) -> np.ndarray:
        (i, j, k) = self.faces[face_id]
        p0, p1, p2 = self.vertices[i], self.vertices[j], self.vertices[k]
        def tri_area(a, b, c):
            return 0.5 * np.linalg.norm(np.cross(b - a, c - a))
        total = tri_area(p0, p1, p2) or 1.0
        w0 = tri_area(point, p1, p2) / total
        w1 = tri_area(p0, point, p2) / total
        w2 = max(0.0, 1.0 - w0 - w1)
        vn = self.vertex_normals()
        n = w0 * vn[i] + w1 * vn[j] + w2 * vn[k]
        length = np.linalg.norm(n) or 1.0
        return n / length

    # ------------------------------------------------------------------ #
    # Vertex queries used by brushes
    # ------------------------------------------------------------------ #
    def vertices_in_ball(self, center: np.ndarray, radius: float,
                         chunk: int = 8192) -> np.ndarray:
        """All vertices whose Euclidean distance to center is <= radius."""
        c = np.asarray(center, dtype=np.float64)
        out = []
        r2 = radius * radius
        for s in range(0, self.n_vertices, chunk):
            e = min(s + chunk, self.n_vertices)
            d2 = np.einsum("ij,ij->i", self.vertices[s:e] - c,
                           self.vertices[s:e] - c)
            out.append(np.nonzero(d2 <= r2)[0] + s)
        if not out:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(out)

    def geodesic_vertices(self, seeds: np.ndarray, max_distance: float) -> np.ndarray:
        """Multi-source Dijkstra over the edge graph, capped at max_distance."""
        from scipy.sparse.csgraph import dijkstra
        adj = self.adjacency
        distances = dijkstra(adj, directed=False, indices=np.asarray(seeds),
                             limit=max_distance, min_only=True)
        return np.nonzero(np.isfinite(distances) & (distances <= max_distance))[0]
