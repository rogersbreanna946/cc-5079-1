"""Procedural test meshes for the sculpting requirements:
thin shell with an ear tab, narrow slit, density variants, disconnected parts.

Shells are built from axis-aligned grid sheets with explicit wall quads, so
the results are guaranteed closed manifolds regardless of sheet offsets.
"""

from __future__ import annotations

import numpy as np

from .mesh import MeshData


def _flip(faces: np.ndarray) -> np.ndarray:
    """Reverse triangle winding (negates face normals)."""
    return faces[:, [0, 2, 1]]


def _grid(nx: int, ny: int, origin, u, v) -> tuple[np.ndarray, np.ndarray]:
    """Regular quad grid triangulated as two triangles per cell, CCW +normal."""
    origin = np.asarray(origin, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    verts = np.asarray([origin + x * u + y * v for y in ys for x in xs],
                       dtype=np.float64)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    return verts, np.asarray(faces, dtype=np.int64)


def _wall(tri_faces: list, top_a: int, top_b: int,
          bot_a: int, bot_b: int) -> None:
    """Quad (top_a, top_b, bot_b, bot_a); winding chosen for outward normals
    given a +z top sheet and a -z bottom sheet."""
    tri_faces.append((top_a, bot_b, top_b))
    tri_faces.append((top_a, bot_a, bot_b))


def _top_boundary_edges(top_faces: list[np.ndarray], top_offsets: list[int]
                        ) -> list[tuple[int, int]]:
    """Boundary edges of the top sheets only (count 1 within top sheets)."""
    from collections import Counter
    cnt: Counter = Counter()
    for faces, off in zip(top_faces, top_offsets):
        for a, b, c in faces:
            for e in ((a, b), (b, c), (c, a)):
                cnt[tuple(sorted((e[0] + off, e[1] + off)))] += 1
    return [e for e, k in cnt.items() if k == 1]


def _walls_from_pairs(verts: np.ndarray, top_count: int,
                      top_boundary: list[tuple[int, int]],
                      thickness: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Wall each top boundary edge to the bottom vertex at the same (x, y),
    creating a mirrored vertex only when no partner exists."""
    by_xy: dict[tuple, list[int]] = {}
    for v in range(len(verts)):
        key = (round(float(verts[v, 0]), 9), round(float(verts[v, 1]), 9))
        by_xy.setdefault(key, []).append(v)
    verts = list(verts)
    new_faces: list[tuple[int, int, int]] = []
    for a, b in top_boundary:
        made = []
        for t in (a, b):
            key = (round(float(verts[t][0]), 9), round(float(verts[t][1]), 9))
            q = next((u for u in by_xy[key] if u != t), None)
            if q is None:
                p = verts[t].copy()
                p[2] = -thickness / 2
                q = len(verts)
                verts.append(p)
                by_xy.setdefault(key, []).append(q)
            made.append(q)
        _wall(new_faces, a, b, made[0], made[1])
    return np.asarray(verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int64)


def _find_vertex(verts: np.ndarray, xyz: np.ndarray, tol: float = 1e-7) -> int:
    d = np.linalg.norm(verts - np.asarray(xyz), axis=1)
    idx = int(np.argmin(d))
    if d[idx] > tol:
        raise ValueError(f"no vertex near {xyz} (nearest distance {d[idx]:.2e})")
    return idx


def _slit_end_caps(verts: np.ndarray, y_lower_edge: float,
                   y_upper_edge: float, length: float,
                   thickness: float) -> np.ndarray:
    """Two triangles per slit end, closing the gap between the strips."""
    zt, zb = thickness / 2, -thickness / 2
    caps = []
    for x in (0.0, length):
        t_hi = _find_vertex(verts, (x, y_upper_edge, zt))
        t_lo = _find_vertex(verts, (x, y_lower_edge, zt))
        b_hi = _find_vertex(verts, (x, y_upper_edge, zb))
        b_lo = _find_vertex(verts, (x, y_lower_edge, zb))
        if x == 0.0:
            caps += [(t_hi, t_lo, b_lo), (t_hi, b_lo, b_hi)]
        else:
            caps += [(t_hi, b_lo, t_lo), (t_hi, b_hi, b_lo)]
    return np.asarray(caps, dtype=np.int64)


def thin_shell_ear(nx: int = 24, ny: int = 24, length: float = 4.0,
                   width: float = 3.0, thickness: float = 0.08,
                   tab_size: float = 0.7) -> MeshData:
    """Closed thin shell with a thin ear tab protruding from one end.

    Both sheets span the full length (main body + tab) on identical (x, y)
    lattices, so every boundary edge closes with a single wall quad. The tab
    is the thin extension beyond x=length; sculpting it must not move the
    opposite sheet, which is only ``thickness`` away.
    """
    tab_cells = max(3, int(round(nx * tab_size / length)))
    dx = length / (nx - 1)
    full_length = dx * (nx + tab_cells - 1)
    top_v, top_f = _grid(nx + tab_cells, ny, (0, 0, thickness / 2),
                         (full_length, 0, 0), (0, width, 0))
    bot_v, bot_f = _grid(nx + tab_cells, ny, (0, 0, -thickness / 2),
                         (full_length, 0, 0), (0, width, 0))
    bot_f = _flip(bot_f)
    n_top = len(top_v)
    verts = np.vstack([top_v, bot_v])
    faces = ([tuple(f) for f in top_f]
             + [tuple(f + n_top) for f in bot_f])
    all_f = np.asarray(faces, dtype=np.int64)
    top_boundary = _top_boundary_edges([top_f], [0])
    verts, walls = _walls_from_pairs(verts, n_top, top_boundary, thickness)
    return MeshData(verts, np.vstack([all_f, walls]))


def slit_shell(nx: int = 40, ny: int = 30, length: float = 4.0,
               width: float = 3.0, thickness: float = 0.4,
               slit_gap: float = 0.12) -> tuple[MeshData, dict]:
    """Closed shell whose top face carries a narrow open slit along x.

    The top is two strips separated by ``slit_gap``; the bottom is whole and
    closes both the outer boundary and the slit via wall quads. Geodesic
    neighbors cross the slit only around its ends; Euclidean ones jump it.
    """
    y_mid = width / 2
    n_upper, n_lower = ny // 2, ny - ny // 2
    bot_ny = n_lower + n_upper + 1
    dy = width / (bot_ny - 1)
    # Pick slit boundaries on the shared uniform y lattice.
    k_gap = max(1, int(round(slit_gap / dy)))
    k_mid = bot_ny // 2
    y_low_seam = (k_mid - k_gap // 2) * dy
    y_high_seam = (k_mid - k_gap // 2 + k_gap) * dy
    top_a_v, top_a_f = _grid(nx, n_upper, (0, y_high_seam, thickness / 2),
                             (length, 0, 0),
                             (0, (n_upper - 1) * dy, 0))
    top_b_v, top_b_f = _grid(nx, n_lower, (0, 0, thickness / 2),
                             (length, 0, 0),
                             (0, (n_lower - 1) * dy, 0))
    # Bottom strips use the identical y lattices, so every top vertex has a
    # bottom partner at the same (x, y); no bottom rows cross the slit gap.
    bot_a_v, bot_a_f = _grid(nx, n_upper, (0, y_high_seam, -thickness / 2),
                             (length, 0, 0),
                             (0, (n_upper - 1) * dy, 0))
    bot_b_v, bot_b_f = _grid(nx, n_lower, (0, 0, -thickness / 2),
                             (length, 0, 0),
                             (0, (n_lower - 1) * dy, 0))
    bot_a_f, bot_b_f = _flip(bot_a_f), _flip(bot_b_f)
    n_a, n_b = len(top_a_v), len(top_b_v)
    off_b, off_bot_a = n_a, n_a + n_b
    off_bot_b = off_bot_a + len(bot_a_v)
    verts = np.vstack([top_a_v, top_b_v, bot_a_v, bot_b_v])
    faces = ([tuple(f) for f in top_a_f]
             + [tuple(f + off_b) for f in top_b_f]
             + [tuple(f + off_bot_a) for f in bot_a_f]
             + [tuple(f + off_bot_b) for f in bot_b_f])
    all_f = np.asarray(faces, dtype=np.int64)
    top_boundary = _top_boundary_edges([top_a_f, top_b_f], [0, off_b])
    verts, walls = _walls_from_pairs(verts, n_a + n_b, top_boundary, thickness)
    all_f = np.vstack([all_f, walls])

    # End caps at x=0 and x=length connect the two strips into one component
    # while the slit along the top stays open.
    y_lower_edge = (n_lower - 1) * dy       # top strip boundary rows
    y_upper_edge = y_high_seam
    cap_faces = _slit_end_caps(verts, y_lower_edge, y_upper_edge,
                               length, thickness)
    out = MeshData(verts, np.vstack([all_f, cap_faces]))

    landmarks = {
        "slit_y": y_mid,
        "slit_low": y_lower_edge,
        "slit_high": y_upper_edge,
        "upper_point": int(np.argmin(np.linalg.norm(
            verts[:, :2] - np.array([length / 2, y_high_seam + width * 0.25]),
            axis=1))),
        "lower_point": int(np.argmin(np.linalg.norm(
            verts[:, :2] - np.array([length / 2, y_low_seam - width * 0.25]),
            axis=1))),
        "sheet_sizes": (n_a, n_b),
    }
    return out, landmarks


def uv_sphere(radius: float = 1.0, n_lat: int = 24, n_lon: int = 32) -> MeshData:
    """UV sphere; vary n_lat/n_lon to test mesh-density independence."""
    verts = [(0, 0, radius)]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2 * np.pi * j / n_lon
            verts.append((radius * np.sin(theta) * np.cos(phi),
                          radius * np.sin(theta) * np.sin(phi),
                          radius * np.cos(theta)))
    south = len(verts)
    verts.append((0, 0, -radius))
    verts = np.asarray(verts, dtype=np.float64)
    faces = []

    def ring(i, j):
        return 1 + (i - 1) * n_lon + (j % n_lon)

    for j in range(n_lon):
        faces.append((0, ring(1, j), ring(1, j + 1)))
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b = ring(i, j), ring(i, j + 1)
            c, d = ring(i + 1, j), ring(i + 1, j + 1)
            faces.append((a, c, d))
            faces.append((a, d, b))
    last = n_lat - 1
    for j in range(n_lon):
        faces.append((ring(last, j), south, ring(last, j + 1)))
    return MeshData(verts, np.asarray(faces, dtype=np.int64))


def two_islands(gap: float = 0.3, radius: float = 1.0) -> MeshData:
    """Two disconnected spheres; a brush wider than the gap still must not
    cross between components."""
    a = uv_sphere(radius, n_lat=16, n_lon=20)
    b = uv_sphere(radius, n_lat=16, n_lon=20)
    b.vertices = b.vertices + np.array([2 * radius + gap, 0, 0])
    b.faces = b.faces + len(a.vertices)
    return MeshData(np.vstack([a.vertices, b.vertices]),
                    np.vstack([a.faces, b.faces]))


# --------------------------------------------------------------------------- #
# Stroke-asset practice pieces: layered sheets, hinges, sharp creases
# --------------------------------------------------------------------------- #
def _closed_box_grid(nx: int, ny: int, origin, u, v, thickness: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    """A closed thin-shell box whose top face is the (u, v) grid at +t/2."""
    top_v, top_f = _grid(nx, ny, origin, u, v)
    bot_v = top_v.copy()
    bot_v[:, 2] = float(origin[2]) - thickness
    bot_f = _flip(top_f)
    n_top = len(top_v)
    verts = np.vstack([top_v, bot_v])
    faces = ([tuple(f) for f in top_f]
             + [tuple(f + n_top) for f in bot_f])
    all_f = np.asarray(faces, dtype=np.int64)
    boundary = _top_boundary_edges([top_f], [0])
    verts, walls = _walls_from_pairs(verts, n_top, boundary, thickness)
    return verts, np.vstack([all_f, walls])


def _merge(meshes: list[MeshData]) -> MeshData:
    verts, faces, offset = [], [], 0
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + offset)
        offset += m.n_vertices
    return MeshData(np.vstack(verts), np.vstack(faces))


def _end_cap_weld(verts: np.ndarray, faces: np.ndarray, x_end: float,
                  y0: float, y1: float, z_upper: float, z_lower: float,
                  thickness: float, nx: int
                  ) -> np.ndarray:
    """Weld two stacked shells at one end: triangulate the rectangle spanning
    the upper/lower end faces at x=x_end, reusing their boundary vertices.
    Shared vertices make the pair a single connected closed manifold."""
    zt_u, zb_u = z_upper, z_upper - thickness
    zt_l, zb_l = z_lower, z_lower - thickness
    levels = [zt_u, zb_u, zt_l, zb_l]
    row: list[list[int]] = []
    for z in levels:
        ids = []
        for j in range(nx):
            y = y0 + (y1 - y0) * j / (nx - 1)
            ids.append(_find_vertex(verts, (x_end, y, z)))
        row.append(ids)
    cap = []
    for band in range(3):
        top_row, bot_row = row[band], row[band + 1]
        for j in range(nx - 1):
            a, b = top_row[j], top_row[j + 1]
            c, d = bot_row[j], bot_row[j + 1]
            cap += [(a, c, d), (a, d, b)]
    return np.asarray(cap, dtype=np.int64)


def hinge_practice_piece(length: float = 4.0, width: float = 1.6,
                         thickness: float = 0.06, layer_gap: float = 0.10,
                         nx: int = 32, ny: int = 14
                         ) -> tuple[MeshData, dict]:
    """Two stacked sheet pairs spanning the same footprint.

    The *hinged* pair is welded at the x=0 end by a shared triangulated cap,
    so the two layers are one connected component: a geodesic stroke crosses
    from one layer to the other only by travelling around through the hinge.

    The *contact* pair is two closed shells separated by ``layer_gap`` with
    no weld anywhere: the layers nearly touch but stay separate components,
    so a stroke on the upper layer can never reach the lower one.
    """
    z_step = thickness + layer_gap
    z_hi_top = 1.5 * z_step
    z_hi_bot = 0.5 * z_step
    z_lo_top = -0.5 * z_step
    z_lo_bot = -1.5 * z_step

    upper_v, upper_f = _closed_box_grid(
        nx, ny, (0.0, 0.0, z_hi_top), (length, 0, 0), (0, width, 0), thickness)
    lower_v, lower_f = _closed_box_grid(
        nx, ny, (0.0, 0.0, z_lo_top), (length, 0, 0), (0, width, 0), thickness)
    off = len(upper_v)
    hinged_v = np.vstack([upper_v, lower_v])
    hinged_f = np.vstack([upper_f, lower_f + off])
    weld = _end_cap_weld(hinged_v, hinged_f, 0.0, 0.0, width,
                         z_hi_top, z_lo_top, thickness, ny)
    hinged = MeshData(hinged_v, np.vstack([hinged_f, weld]))

    # Contact pair: two independent shells, same footprint, no weld.
    contact_upper = _closed_box_grid(nx, ny, (0.0, 0.0, z_hi_bot),
                                     (length, 0, 0), (0, width, 0), thickness)
    contact_lower = _closed_box_grid(nx, ny, (0.0, 0.0, z_lo_bot),
                                     (length, 0, 0), (0, width, 0), thickness)
    contact = _merge([MeshData(*contact_upper), MeshData(*contact_lower)])

    piece = _merge([hinged, contact])
    n_hinged = hinged.n_vertices
    comp = piece.components
    landmarks = {
        "hinged_vertex_count": n_hinged,
        "hinged_components": sorted(set(int(c) for c in comp[:n_hinged])),
        "contact_components": sorted(set(int(c) for c in comp[n_hinged:])),
        "length": length,
        "width": width,
        "thickness": thickness,
        "layer_gap": layer_gap,
        "layer_z": {"hinged_upper": z_hi_top, "hinged_lower": z_lo_top,
                    "contact_upper": z_hi_bot, "contact_lower": z_lo_bot},
    }
    return piece, landmarks


def sharp_crease_sheet(nx: int = 36, ny: int = 18, length: float = 4.0,
                       width: float = 3.0, thickness: float = 0.06,
                       crease_angle_deg: float = 70.0
                       ) -> tuple[MeshData, dict]:
    """Two planar facets meeting at a sharp ridge running along the x axis.

    The top surface is a roof with a single hard crease at y = width/2;
    variable-pressure strokes crossing the crease exercise the brush on a
    genuinely non-smooth surface. Closed thin shell via wall quads.
    """
    half = width / 2
    rise = half * np.tan(np.deg2rad(crease_angle_deg) / 2.0)
    rows = ny // 2
    ys = np.concatenate([np.linspace(0.0, half, rows + 1),
                         np.linspace(half, width, rows + 1)[1:]])
    xs = np.linspace(0.0, length, nx)
    top = np.asarray([[x, y, rise * (1.0 - abs(y - half) / half)]
                      for y in ys for x in xs], dtype=np.float64)
    faces = []
    nxx = nx
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nxx + i
            faces += [(a, a + 1, a + nxx + 1), (a, a + nxx + 1, a + nxx)]
    top_f = np.asarray(faces, dtype=np.int64)
    bot = top.copy()
    bot[:, 2] -= thickness
    bot_f = _flip(top_f)
    n_top = len(top)
    verts = np.vstack([top, bot])
    all_f = np.vstack([top_f, bot_f + n_top])
    boundary = _top_boundary_edges([top_f], [0])
    verts, walls = _walls_from_pairs(verts, n_top, boundary, thickness)
    mesh = MeshData(verts, np.vstack([all_f, walls]))
    landmarks = {"crease_y": half, "crease_rise": float(rise),
                 "crease_vertex_rows": [rows * nx + i for i in range(nx)]}
    return mesh, landmarks


def topology_preserved_source() -> tuple[MeshData, dict]:
    """A clean manifold source with explicit topology (adjacency graph),
    from which geodesic reference stroke domains are generated."""
    mesh, lm = sharp_crease_sheet()
    lm["source_kind"] = "topology_preserved"
    lm["has_topology"] = True
    return mesh, lm


def scan_points_source(seed: int = 7) -> tuple[MeshData, dict]:
    """A point-sampled version of the crease sheet: vertices keep their
    positions but faces are dropped, so no edge graph / connectivity exists.

    Represents a raw scan. A connection claim (operator-authored weld table)
    is required before any release criterion may reference affected sets.
    """
    base, lm = sharp_crease_sheet()
    rng = np.random.default_rng(seed)
    kept = np.sort(rng.choice(base.n_vertices,
                              size=int(base.n_vertices * 0.55), replace=False))
    points = base.vertices[kept].copy()
    points += rng.normal(scale=0.004, size=points.shape)  # scan noise
    empty = np.zeros((0, 3), dtype=np.int64)
    mesh = MeshData(points, empty)
    lm = dict(lm)
    lm.update({"source_kind": "scan_points", "has_topology": False,
               "point_count": int(len(points)), "seed": seed,
               "claimed_connections": []})
    return mesh, lm
