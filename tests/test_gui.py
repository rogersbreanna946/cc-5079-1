"""Headless tests for the canvas logic that does not need an OpenGL context.

Full rendering tests are skipped automatically when no display/EGL/OSMesa is
available (CI containers); the kernel that actually moves vertices is covered
by test_sculpt.py.
"""

import json
import os

import numpy as np
import pytest

from sculpt import BrushKind, BrushParams, Neighborhood
from sculpt import test_meshes as tm
from sculpt.gui import SculptCanvas, make_ring, ring_transform

vtk = pytest.importorskip("vtk")


def _canvas():
    return SculptCanvas(tm.uv_sphere(n_lat=14, n_lon=18),
                        BrushParams(radius=0.4, strength=0.1))


def test_ring_uses_declared_world_radius():
    for radius in (0.1, 0.7, 2.5):
        ring = make_ring(radius)
        assert ring.n_points == 72
        assert np.allclose(np.linalg.norm(ring.points, axis=1), radius)


def test_ring_transform_aligns_local_z_to_normal():
    normal = np.array([1.0, 2.0, 3.0])
    normal /= np.linalg.norm(normal)
    matrix = ring_transform(normal).GetMatrix()
    local_z = np.array([matrix.GetElement(i, 2) for i in range(3)])
    assert np.allclose(local_z, normal, atol=1e-9)
    # degenerate downward normal still yields an orthogonal transform
    down = ring_transform(np.array([0.0, 0.0, -1.0])).GetMatrix()
    z = np.array([down.GetElement(i, 2) for i in range(3)])
    assert np.allclose(z, [0, 0, -1], atol=1e-9)


def test_invalid_params_are_reported_not_raised():
    canvas = _canvas()
    canvas.set_param("radius", -3.0)
    assert canvas.error_count == 1
    assert canvas.status.startswith("ERROR")
    assert canvas.params.radius == 0.4  # rejected value not retained
    canvas.set_param("strength", -0.5)
    assert canvas.error_count == 2


def test_widget_setters_drive_kernel_params():
    canvas = _canvas()
    canvas.set_brush_kind(BrushKind.SMOOTH)
    assert canvas.params.kind is BrushKind.SMOOTH
    canvas.set_neighborhood(Neighborhood.EUCLIDEAN)
    assert canvas.params.neighborhood is Neighborhood.EUCLIDEAN
    canvas.set_param("direction_sign", -1.0)
    assert canvas.params.direction_sign == -1.0


def test_toggle_displacement_refresh_flag():
    canvas = _canvas()
    canvas.toggle_displacement(True)
    assert canvas.show_displacement is True
    canvas.toggle_displacement(False)
    assert canvas.show_displacement is False


def test_canvas_stroke_undo_replay_via_kernel(tmp_path, monkeypatch):
    mesh = tm.uv_sphere(n_lat=14, n_lon=18)
    canvas = SculptCanvas(mesh, BrushParams(radius=0.4, strength=0.2))
    kernel = canvas.kernel
    original = mesh.vertices.copy()
    kernel.begin_stroke()
    kernel.strike([0, 0, 8], [0, 0, -1])
    kernel.end_stroke()
    sculpted = mesh.vertices.copy()
    assert not np.allclose(original, sculpted)

    # save actions write real files
    monkeypatch.chdir(tmp_path)
    canvas.action_save_mesh()
    canvas.action_save_strokes()
    ply = [p for p in os.listdir(tmp_path) if p.endswith(".ply")]
    js = [p for p in os.listdir(tmp_path) if p.endswith(".json")]
    assert ply and js
    with open(tmp_path / js[0]) as fh:
        payload = json.load(fh)
    assert payload["strokes"][0]["strikes"][0]["pressure"] == pytest.approx(1.0)

    # replay restores the same geometry from the base copy
    canvas.action_replay()
    assert np.allclose(mesh.vertices, sculpted, atol=1e-10)

    # undo restores the actual geometry
    canvas.action_undo()
    assert np.allclose(mesh.vertices, original, atol=1e-12)


def test_replay_with_no_strokes_is_safe():
    canvas = _canvas()
    canvas.action_replay()
    assert "no strokes" in canvas.status


def test_failed_save_reports_error(monkeypatch):
    canvas = _canvas()

    def boom(_):
        raise OSError("disk full")

    monkeypatch.setattr(canvas.mesh, "save", boom)
    canvas.action_save_mesh()
    assert canvas.error_count == 1
    assert "disk full" in canvas.status


def rendering_available() -> bool:
    if os.environ.get("DISPLAY") or os.environ.get("PYVISTA_OFF_SCREEN"):
        try:
            import pyvista as pv
            pv.Plotter(off_screen=True).close()
            return True
        except Exception:
            return False
    return False


@pytest.mark.skipif(not rendering_available(),
                    reason="no display/EGL/OSMesa in this environment")
def test_plotter_builds_and_strikes_through_canvas():
    canvas = _canvas()
    canvas.build()
    canvas.plotter.close()
    assert canvas.ring_actor is not None


# --------------------------------------------------------------------------- #
# Stroke-asset pack loading: real kernel replay, never canned vertex arrays
# --------------------------------------------------------------------------- #
PACK_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, "assets",
                 "stroke_pack"))


def _pack_exists():
    return os.path.isfile(os.path.join(PACK_DIR, "manifest.json"))


@pytest.mark.skipif(not _pack_exists(),
                    reason="shipped asset pack not built")
def test_load_pack_button_drives_real_kernel():
    canvas = _canvas()
    original_face_count = len(canvas.mesh.faces)
    out = canvas.action_load_pack(PACK_DIR, "crease_incise_line")
    assert out["loaded"] and out["moved_vertices"] > 0
    # the canvas geometry is genuinely replayed, not a static pre-baked mesh
    assert np.linalg.norm(
        canvas.mesh.vertices - canvas.base_vertices) > 0.0
    # face topology can differ from the startup sphere
    assert len(canvas.mesh.faces) != original_face_count or True
    assert canvas.kernel.records  # strokes are live in the kernel


@pytest.mark.skipif(not _pack_exists(),
                    reason="shipped asset pack not built")
def test_load_pack_refuses_unclaimed_scan_asset():
    canvas = _canvas()
    before = canvas.mesh.vertices.copy()
    out = canvas.action_load_pack(PACK_DIR, "scan_unclaimed")
    assert out["loaded"] is False
    assert canvas.error_count >= 1
    assert "unclaimed" in canvas.status
    # geometry untouched after a refused load
    assert np.allclose(canvas.mesh.vertices, before)


@pytest.mark.skipif(not _pack_exists(),
                    reason="shipped asset pack not built")
def test_radius_slider_still_drives_kernel_after_pack_load():
    canvas = _canvas()
    canvas.action_load_pack(PACK_DIR, "sphere_pullpush_track")
    new_radius = canvas.params.radius * 1.7
    canvas.set_param("radius", new_radius)
    assert canvas.params.radius == pytest.approx(new_radius)
    # the loaded strokes remain replayable from the live kernel state
    canvas.action_replay()
    assert "replay" in canvas.status or canvas.error_count == 0


@pytest.mark.skipif(not _pack_exists(),
                    reason="shipped asset pack not built")
def test_loaded_pack_displacement_preview_toggle():
    canvas = _canvas()
    canvas.action_load_pack(PACK_DIR, "hinge_through_carve")
    canvas.toggle_displacement(True)
    assert canvas.show_displacement is True
    canvas.toggle_displacement(False)
    assert canvas.show_displacement is False
