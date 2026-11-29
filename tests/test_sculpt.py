import numpy as np
import pytest

from sculpt import (BrushKind, BrushParams, Neighborhood, SculptKernel,
                    MeshData, load_strokes)
from sculpt import test_meshes as tm


# --------------------------------------------------------------------------- #
# Mesh construction invariants
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("builder", [
    lambda: tm.thin_shell_ear(),
    lambda: tm.uv_sphere(n_lat=12, n_lon=16),
    lambda: tm.uv_sphere(n_lat=36, n_lon=48),
])
def test_meshes_are_manifold_single_component(builder):
    m = builder()
    assert len(set(m.components)) == 1
    counts = edge_multiplicity(m)
    assert all(v == 2 for v in counts.values())


def test_slit_is_single_component_with_open_slit():
    m, lm = tm.slit_shell()
    assert len(set(m.components)) == 1
    counts = edge_multiplicity(m)
    boundary = [e for e, k in counts.items() if k != 2]
    # 4 vertical wall edges (same y, z +/-) + 4 end-cap edges (same z, x=0/L)
    assert len(boundary) == 8
    seam_ys = {round(lm["slit_low"], 9), round(lm["slit_high"], 9)}
    vertical = [e for e in boundary
                if abs(m.vertices[e[0], 1] - m.vertices[e[1], 1]) < 1e-9]
    cap_edges = [e for e in boundary
                 if abs(m.vertices[e[0], 2] - m.vertices[e[1], 2]) < 1e-9]
    assert len(vertical) == 4 and len(cap_edges) == 4
    for a, b in vertical:
        assert round(float(m.vertices[a, 1]), 9) in seam_ys
    for a, b in cap_edges:
        assert m.vertices[a, 0] in (0.0, pytest.approx(4.0))
        assert {round(float(m.vertices[a, 1]), 9),
                round(float(m.vertices[b, 1]), 9)} == seam_ys


def edge_multiplicity(mesh: MeshData):
    from collections import Counter
    c = Counter()
    for a, b, cc in mesh.faces:
        for e in ((a, b), (b, cc), (cc, a)):
            c[tuple(sorted(e))] += 1
    return c


def test_two_islands_have_two_components():
    m = tm.two_islands()
    assert len(set(m.components)) == 2


# --------------------------------------------------------------------------- #
# Pull / push brush semantics
# --------------------------------------------------------------------------- #
def test_pull_push_moves_along_vertex_normals():
    m = tm.uv_sphere(radius=1.0, n_lat=24, n_lon=32)
    k = SculptKernel(m, BrushParams(kind=BrushKind.PULL_PUSH,
                                    radius=0.4, strength=0.2))
    before = m.vertices.copy()
    normals_before = m.vertex_normals()
    k.begin_stroke()
    r = k.strike(np.array([0.0, 0.0, 8.0]), np.array([0, 0, -1.0]))
    k.end_stroke()
    assert r.hit
    delta = m.vertices - before
    moved = np.linalg.norm(delta, axis=1) > 1e-12
    assert moved.sum() > 0
    # every displacement is parallel to that vertex's pre-strike normal
    for v in np.where(moved)[0]:
        n = normals_before[v]
        d = delta[v]
        assert abs(np.dot(d, n) - np.linalg.norm(d)) < 1e-10


def test_push_outward_grows_radius_pull_shrinks():
    def sculpt(sign):
        m = tm.uv_sphere(radius=1.0, n_lat=24, n_lon=32)
        p = BrushParams(kind=BrushKind.PULL_PUSH, radius=0.4,
                        strength=0.2, direction_sign=sign)
        k = SculptKernel(m, p)
        k.begin_stroke()
        k.strike(np.array([0.0, 0.0, 8.0]), np.array([0, 0, -1.0]))
        k.end_stroke()
        return np.linalg.norm(m.vertices, axis=1)

    base = np.linalg.norm(tm.uv_sphere(1.0, 24, 32).vertices, axis=1)
    assert (sculpt(1.0) - base).max() > 0     # push outward
    assert (sculpt(-1.0) - base).min() < 0    # pull inward


def test_falloff_is_max_at_center_zero_at_edge():
    p = BrushParams(radius=1.0, strength=1.0)
    w = p.falloff_weights(np.array([0.0, 0.5, 1.0]))
    assert w[0] == pytest.approx(1.0)
    assert w[-1] == pytest.approx(0.0)
    assert 0 < w[1] < 1


# --------------------------------------------------------------------------- #
# Thin shell: back vertices must follow the front surface, not the screen
# --------------------------------------------------------------------------- #
def test_thin_shell_back_vertices_not_moved():
    m = tm.thin_shell_ear(thickness=0.08)
    k = SculptKernel(m, BrushParams(radius=0.4, strength=0.15))
    before = m.vertices.copy()
    k.begin_stroke()
    # aim at the middle of the protruding ear tab, straight down through it
    r = k.strike(np.array([4.35, 1.5, 5.0]), np.array([0, 0, -1.0]))
    k.end_stroke()
    assert r.hit
    moved = np.where(np.linalg.norm(m.vertices - before, axis=1) > 1e-12)[0]
    assert len(moved) > 0
    # the back sheet sits at z = -thickness/2 before sculpting
    assert np.all(before[moved, 2] > 0)


def test_brush_radius_larger_than_thickness_still_skips_back_face():
    # Euclidean ball engulfs both sheets; back-face rejection must still hold.
    m = tm.thin_shell_ear(thickness=0.08)
    k = SculptKernel(m, BrushParams(radius=2.0, strength=0.15,
                                    neighborhood=Neighborhood.EUCLIDEAN))
    before = m.vertices.copy()
    k.begin_stroke()
    k.strike(np.array([4.35, 1.5, 5.0]), np.array([0, 0, -1.0]))
    k.end_stroke()
    moved = np.where(np.linalg.norm(m.vertices - before, axis=1) > 1e-12)[0]
    assert len(moved) > 0
    assert np.all(before[moved, 2] > 0)


def test_back_face_isolation_holds_across_mixed_strokes():
    # Membership is fixed from the ORIGINAL mesh: deformed top vertices may
    # cross the mid-plane, but the back sheet itself must never be selected.
    n_top = len(tm.thin_shell_ear(thickness=0.08).vertices) // 2
    points = [(4.2, 0.8), (4.5, 1.6), (4.3, 2.3), (4.6, 1.2)]
    for mode in (Neighborhood.GEODESIC, Neighborhood.EUCLIDEAN):
        m = tm.thin_shell_ear(thickness=0.08)
        before = m.vertices.copy()
        k = SculptKernel(m, BrushParams(radius=0.5, strength=0.12,
                                        neighborhood=mode))
        for i, (x, y) in enumerate(points):
            k.params.direction_sign = 1.0 if i % 2 else -1.0
            k.begin_stroke()
            r = k.strike([x, y, 5.0], [0, 0, -1.0], pressure=0.8)
            k.end_stroke()
            assert np.all(r.affected < n_top)
        moved = np.where(np.linalg.norm(m.vertices - before, axis=1) > 1e-12)[0]
        assert np.all(moved < n_top)


# --------------------------------------------------------------------------- #
# Disconnected parts and the slit: component + neighborhood selection
# --------------------------------------------------------------------------- #
def test_disconnected_components_never_sculpted_together():
    m = tm.two_islands(gap=0.3)
    n_first = int((m.components == 0).sum())
    # radius easily bridges the gap in Euclidean terms
    k = SculptKernel(m, BrushParams(radius=3.0, strength=0.2,
                                    neighborhood=Neighborhood.EUCLIDEAN))
    before = m.vertices.copy()
    k.begin_stroke()
    r = k.strike(np.array([0.0, 0.0, 10.0]), np.array([0, 0, -1.0]))
    k.end_stroke()
    moved = np.where(np.linalg.norm(m.vertices - before, axis=1) > 1e-12)[0]
    assert len(moved) > 0
    assert np.all(moved < n_first)
    assert np.all(r.affected < n_first)


def test_slit_geodesic_does_not_jump_gap_euclidean_does():
    m, lm = tm.slit_shell()
    origin = np.array([2.0, lm["slit_high"] + 0.05, 10.0])
    direction = np.array([0, 0, -1.0])
    radius = 0.6  # well above the ~0.2 slit gap

    geo = SculptKernel(tm.slit_shell()[0],
                       BrushParams(radius=radius, strength=0.1,
                                   neighborhood=Neighborhood.GEODESIC))
    geo.begin_stroke()
    rg = geo.strike(origin, direction)
    geo.end_stroke()
    across_geo = rg.affected[geo.mesh.vertices[rg.affected, 1]
                             <= lm["slit_low"]]
    assert len(across_geo) == 0

    euc = SculptKernel(tm.slit_shell()[0],
                       BrushParams(radius=radius, strength=0.1,
                                   neighborhood=Neighborhood.EUCLIDEAN))
    euc.begin_stroke()
    re = euc.strike(origin, direction)
    euc.end_stroke()
    across_euc = re.affected[euc.mesh.vertices[re.affected, 1]
                             <= lm["slit_low"]]
    assert len(across_euc) > 0


# --------------------------------------------------------------------------- #
# World-space scale: zoom must not change the declared world radius
# --------------------------------------------------------------------------- #
def test_radius_is_world_space_independent_of_view():
    m = tm.uv_sphere(radius=1.0)
    p = BrushParams(radius=0.5)
    k = SculptKernel(m, p)
    k.begin_stroke()
    r = k.strike(np.array([0.0, 0.0, 8.0]), np.array([0, 0, -1.0]))
    k.end_stroke()
    hit_point = r.point
    distances = np.linalg.norm(m.vertices[r.affected] - hit_point, axis=1)
    assert distances.max() <= 0.5 + 1e-9
    # the same radius on a uniformly scaled mesh selects proportionally
    big = tm.uv_sphere(radius=10.0)
    kb = SculptKernel(big, BrushParams(radius=0.5))
    kb.begin_stroke()
    rb = kb.strike(np.array([0.0, 0.0, 80.0]), np.array([0, 0, -1.0]))
    kb.end_stroke()
    assert len(rb.affected) < len(r.affected)


def test_density_independent_footprint_shape():
    coarse = tm.uv_sphere(radius=1.0, n_lat=12, n_lon=16)
    fine = tm.uv_sphere(radius=1.0, n_lat=36, n_lon=48)
    radius = 0.4
    for m in (coarse, fine):
        k = SculptKernel(m, BrushParams(radius=radius, strength=0.2))
        k.begin_stroke()
        r = k.strike(np.array([0.0, 0.0, 8.0]), np.array([0, 0, -1.0]))
        k.end_stroke()
        d = np.linalg.norm(m.vertices[r.affected] - r.point, axis=1)
        assert d.max() <= radius + 1e-9
    # denser mesh simply samples the same world footprint more finely
    kc = SculptKernel(coarse, BrushParams(radius=radius))
    kf = SculptKernel(fine, BrushParams(radius=radius))
    kc.begin_stroke(); rc = kc.strike([0, 0, 8], [0, 0, -1]); kc.end_stroke()
    kf.begin_stroke(); rf = kf.strike([0, 0, 8], [0, 0, -1]); kf.end_stroke()
    assert len(rf.affected) > len(rc.affected)


# --------------------------------------------------------------------------- #
# Smooth brush semantics
# --------------------------------------------------------------------------- #
def test_smooth_relaxes_vertices_toward_neighbor_centroid():
    # Flat grid with one spiked vertex: Laplacian relaxation must pull it back.
    n = 11
    xs = np.linspace(-1, 1, n)
    ys = np.linspace(-1, 1, n)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs])
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b, c, d = a + 1, a + n, a + n + 1
            faces += [(a, b, d), (a, d, c)]
    m = MeshData(verts, np.asarray(faces))
    center = n * n // 2
    m.vertices[center, 2] = 0.5
    energy0 = float(np.abs(m.vertices[:, 2]).sum())

    k = SculptKernel(m, BrushParams(kind=BrushKind.SMOOTH,
                                    radius=0.6, strength=1.0))
    k.begin_stroke()
    r = k.strike([0, 0, 5], [0, 0, -1])
    k.end_stroke()
    assert r.hit and center in r.affected
    assert abs(m.vertices[center, 2]) < 0.5
    assert float(np.abs(m.vertices[:, 2]).sum()) < energy0
    # brush footprint is declared in the surface plane; check x/y extent
    xy = m.vertices[r.affected, :2] - r.point[:2]
    assert np.linalg.norm(xy, axis=1).max() <= 0.6 + 1e-9


# --------------------------------------------------------------------------- #
# Undo restores real geometry; replay is deterministic
# --------------------------------------------------------------------------- #
def test_undo_redo_restore_geometry():
    m = tm.uv_sphere(n_lat=18, n_lon=24)
    original = m.vertices.copy()
    k = SculptKernel(m, BrushParams(radius=0.5, strength=0.2))
    k.begin_stroke()
    k.strike([0, 0, 8], [0, 0, -1])
    sculpted = m.vertices.copy()
    k.end_stroke()
    assert not np.allclose(sculpted, original)
    assert k.undo()
    assert np.allclose(m.vertices, original)
    assert k.redo()
    assert np.allclose(m.vertices, sculpted)


def test_stroke_replay_reproduces_geometry(tmp_path):
    m = tm.uv_sphere(n_lat=18, n_lon=24)
    k = SculptKernel(m, BrushParams(radius=0.5, strength=0.2))
    for i in range(3):
        k.begin_stroke()
        k.strike([0.2 * i, -0.1 * i, 8], [0, 0, -1], pressure=0.6 + 0.1 * i)
        k.end_stroke()
    sculpted = m.vertices.copy()
    stroke_file = tmp_path / "strokes.json"
    k.save_strokes(str(stroke_file))

    fresh = tm.uv_sphere(n_lat=18, n_lon=24)
    k2 = SculptKernel(fresh, BrushParams())
    records = load_strokes(str(stroke_file))
    k2.replay(records, verify=True)
    assert np.allclose(fresh.vertices, sculpted, atol=1e-10)


def test_replay_detects_divergence():
    m = tm.uv_sphere(n_lat=18, n_lon=24)
    k = SculptKernel(m, BrushParams(radius=0.5, strength=0.2))
    k.begin_stroke()
    k.strike([0, 0, 8], [0, 0, -1])
    rec = k.end_stroke()
    # corrupt the recorded affected set
    rec.strikes[0].affected_vertices.append(999999)
    fresh = tm.uv_sphere(n_lat=18, n_lon=24)
    k2 = SculptKernel(fresh, BrushParams())
    with pytest.raises(RuntimeError):
        k2.replay([rec], verify=True)


def test_identical_inputs_give_identical_outputs():
    rays = [([0.1 * i, -0.13 * i, 8.0], [0, 0, -1], 0.5 + 0.1 * (i % 3))
            for i in range(6)]

    def run():
        mm = tm.uv_sphere(n_lat=20, n_lon=28)
        kk = SculptKernel(mm, BrushParams(radius=0.5, strength=0.2))
        kk.begin_stroke()
        for o, d, pr in rays:
            kk.strike(o, d, pressure=pr)
        kk.end_stroke()
        return mm.vertices.copy()

    assert np.allclose(run(), run(), atol=1e-12)


# --------------------------------------------------------------------------- #
# Persistence: real mesh export, not vertex colors
# --------------------------------------------------------------------------- #
def test_mesh_roundtrip_preserves_displaced_geometry(tmp_path):
    m = tm.uv_sphere(n_lat=18, n_lon=24)
    k = SculptKernel(m, BrushParams(radius=0.5, strength=0.3))
    k.begin_stroke()
    k.strike([0, 0, 8], [0, 0, -1])
    k.end_stroke()
    out = tmp_path / "sculpted.ply"
    m.save(str(out))
    reloaded = MeshData.load(str(out))
    assert np.allclose(reloaded.vertices, m.vertices, atol=1e-7)
    assert np.array_equal(reloaded.faces, m.faces)
    # untouched region of the sphere is still on the unit sphere
    far = reloaded.vertices[reloaded.vertices[:, 2] < -0.8]
    assert np.allclose(np.linalg.norm(far, axis=1), 1.0, atol=1e-6)


def test_miss_applies_no_change_and_records_nothing():
    m = tm.uv_sphere()
    before = m.vertices.copy()
    k = SculptKernel(m, BrushParams())
    k.begin_stroke()
    r = k.strike([100, 100, 100], [1, 0, 0])
    rec = k.end_stroke()
    assert not r.hit and len(r.affected) == 0
    assert np.allclose(m.vertices, before)
    assert rec is None  # empty strokes are not retained
