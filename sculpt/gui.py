"""Interactive sculpting canvas built on PyVista/VTK and driven by SculptKernel.

Launch
------
    python -m sculpt.gui                 # built-in thin-shell ear scene
    python -m sculpt.gui mesh.obj        # any mesh trimesh can read

Interaction
-----------
Left mouse drag  : sculpt (strike the real surface under the cursor)
Right/middle drag: orbit / pan (default VTK camera controls)
Keys u / r       : undo / redo

Every slider and checkbox mutates the kernel's BrushParams, so the widgets are
views over the sculpting brush rather than a separate state. Kernel failures
are reported in the status line. The brush ring is built at the declared world
radius and placed on the hit surface, so zoom changes its screen size but never
its world footprint.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pyvista as pv
import vtk

from .brush import BrushKind, BrushParams, Neighborhood
from .kernel import SculptKernel
from .mesh import MeshData
from .stroke import StrokeRecord

try:  # pen pressure exists only on some VTK builds
    _GET_PRESSURE = vtk.vtkRenderWindowInteractor.GetPointerPressure
except AttributeError:  # pragma: no cover - build dependent
    _GET_PRESSURE = None


def pressure_from_interactor(interactor) -> float:
    """Best-effort tablet pressure; 1.0 when the build has no pressure API."""
    if _GET_PRESSURE is None:
        return 1.0
    try:
        return float(np.clip(float(_GET_PRESSURE(interactor)), 0.0, 1.0))
    except Exception:
        return 1.0


def screen_to_ray(plotter, x: float, y: float):
    """Map a display pixel to a world-space ray from the camera eye."""
    coord = vtk.vtkCoordinate()
    coord.SetCoordinateSystemToDisplay()
    coord.SetValue(float(x), float(y), 0.0)
    near = np.array(coord.GetComputedWorldValue(plotter.renderer))
    coord.SetValue(float(x), float(y), 1.0)
    far = np.array(coord.GetComputedWorldValue(plotter.renderer))
    direction = far - near
    norm = np.linalg.norm(direction)
    if norm == 0.0:
        return None
    origin = np.array(plotter.camera.position, dtype=np.float64)
    return origin, direction / norm


def make_ring(radius: float, segments: int = 72) -> pv.PolyData:
    """A unit-circle polyline scaled to the declared world radius."""
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    points = np.column_stack([radius * np.cos(angles),
                              radius * np.sin(angles),
                              np.zeros(segments)])
    connectivity = np.array([segments, *range(segments)], dtype=np.int64)
    return pv.PolyData(points, lines=connectivity)


def ring_transform(normal: np.ndarray) -> vtk.vtkTransform:
    """Rotation taking the ring's local +z onto the surface normal."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / (np.linalg.norm(normal) or 1.0)
    z_axis = np.array([0.0, 0.0, 1.0])
    transform = vtk.vtkTransform()
    transform.PostMultiply()
    if normal[2] < -0.999:
        transform.RotateWXYZ(180, 1, 0, 0)
    elif abs(float(normal @ z_axis)) <= 0.999:
        axis = np.cross(z_axis, normal)
        angle = np.degrees(np.arccos(np.clip(normal @ z_axis, -1.0, 1.0)))
        transform.RotateWXYZ(angle, *axis)
    return transform


class SculptCanvas:
    def __init__(self, mesh: MeshData, params: BrushParams | None = None,
                 title: str = "Sculpt Canvas", off_screen: bool = False):
        self.mesh = mesh
        extent = mesh.extent
        self.params = params or BrushParams(
            radius=max(0.05, 0.1 * extent),
            strength=0.1 * extent)
        self.kernel = SculptKernel(mesh, self.params)
        self.title = title
        self.off_screen = off_screen
        self.base_vertices = mesh.vertices.copy()
        self.plotter: pv.Plotter | None = None
        self.ring_actor = None
        self.show_displacement = False
        self.dragging = False
        self.last_xy: tuple[int, int] | None = None
        self.status = ""
        self.error_count = 0

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def build(self) -> pv.Plotter:
        pl = pv.Plotter(window_size=(1200, 800), off_screen=self.off_screen,
                        title=self.title)
        self.plotter = pl
        self._add_mesh_actor()
        self.ring_actor = pl.add_mesh(
            make_ring(self.params.radius), color="yellow", line_width=3,
            name="brush_ring", pickable=False, opacity=0.95)
        self.ring_actor.SetVisibility(False)
        pl.add_text("", name="status", font_size=9, position=(10, 14),
                    color="yellow")
        self._build_widgets()
        self._bind_events()
        pl.camera_position = "iso"
        pl.reset_camera()
        return pl

    def _pyvista_grid(self) -> pv.PolyData:
        faces = np.column_stack(
            [np.full(len(self.mesh.faces), 3), self.mesh.faces]).ravel()
        return pv.PolyData(np.asarray(self.mesh.vertices), faces=faces)

    def _add_mesh_actor(self):
        grid = self._pyvista_grid()
        if self.show_displacement:
            grid["displacement"] = np.linalg.norm(
                self.mesh.vertices - self.base_vertices, axis=1)
            self.plotter.add_mesh(grid, scalars="displacement", cmap="turbo",
                                  name="sculpt_mesh", show_scalar_bar=True)
        else:
            self.plotter.add_mesh(grid, color="lightsteelblue",
                                  name="sculpt_mesh")

    def refresh_mesh(self):
        if self.plotter is None:
            return
        self.plotter.remove_actor("sculpt_mesh")
        self._add_mesh_actor()
        self.plotter.render()

    # ------------------------------------------------------------------ #
    # Widgets — callbacks write straight into the kernel BrushParams
    # ------------------------------------------------------------------ #
    def _build_widgets(self):
        pl = self.plotter
        extent = self.mesh.extent
        xa, xb = 0.34, 0.96
        pl.add_slider_widget(
            lambda v: self.set_param("radius", float(v)),
            rng=(extent * 0.01, extent * 0.5), value=self.params.radius,
            title="Radius (world units)", pointa=(xa, 0.93), pointb=(xb, 0.93),
            style="modern")
        pl.add_slider_widget(
            lambda v: self.set_param("strength", float(v)),
            rng=(0.0, extent * 0.25), value=self.params.strength,
            title="Strength", pointa=(xa, 0.875), pointb=(xb, 0.875),
            style="modern")

        self._toggle_buttons = {}
        toggles = [
            (10, lambda on: self.set_brush_kind(
                BrushKind.PULL_PUSH if on else BrushKind.SMOOTH),
             self.params.kind is BrushKind.PULL_PUSH, "tab:blue"),
            (110, lambda on: self.set_param("direction_sign",
                                            1.0 if on else -1.0),
             self.params.direction_sign > 0, "tab:green"),
            (210, lambda on: self.set_neighborhood(
                Neighborhood.GEODESIC if on else Neighborhood.EUCLIDEAN),
             self.params.neighborhood is Neighborhood.GEODESIC, "tab:purple"),
            (310, self.toggle_displacement, False, "tab:orange"),
        ]
        for position, callback, initial, color in toggles:
            btn = pl.add_checkbox_button_widget(
                callback, value=initial, position=(position, 705),
                color_on=color, color_off="grey")
            self._toggle_buttons[position] = btn

        actions = [("Undo", self.action_undo), ("Redo", self.action_redo),
                   ("Save mesh", self.action_save_mesh),
                   ("Save strokes", self.action_save_strokes),
                   ("Replay", self.action_replay),
                   ("Load pack", self.action_load_pack)]
        for i, (_, callback) in enumerate(actions):
            pl.add_checkbox_button_widget(
                self._as_momentary(callback), value=False,
                position=(430 + i * 110, 705), color_on="tab:cyan",
                color_off="lightgrey")
        pl.add_text("Blue: Pull/Push vs Smooth   Green: push / Red: pull   "
                    "Purple: geodesic / Grey: euclidean   Orange: displacement",
                    font_size=8, position=(10, 745), color="white")

    def _as_momentary(self, callback):
        def handler(pressed):
            if not pressed:
                return
            try:
                callback()
            except Exception as exc:  # surface the failure in the brush UI
                self.report_error(exc)
        return handler

    # ------------------------------------------------------------------ #
    # Kernel-driven setters; invalid input is reported, never raised
    # ------------------------------------------------------------------ #
    def set_param(self, name: str, value):
        previous = getattr(self.params, name)
        try:
            setattr(self.params, name, value)
            self.params.validate()
            if name == "radius":
                self.update_ring_geometry()
            self.set_status(f"{name} = {value:g}")
        except Exception as exc:
            setattr(self.params, name, previous)  # reject the bad value
            self.report_error(exc)

    def set_brush_kind(self, kind: BrushKind):
        self.params.kind = kind
        self.set_status(f"brush = {kind.value}")

    def set_neighborhood(self, mode: Neighborhood):
        self.params.neighborhood = mode
        self.set_status(f"neighborhood = {mode.value}")

    def toggle_displacement(self, on: bool):
        self.show_displacement = bool(on)
        self.refresh_mesh()
        self.set_status("displacement overlay " + ("on" if on else "off"))

    def report_error(self, exc: Exception):
        self.error_count += 1
        self.set_status(f"ERROR: {exc}")

    def set_status(self, text: str):
        self.status = text
        if self.plotter is not None:
            self.plotter.add_text(text, name="status", font_size=9,
                                  position=(10, 14), color="yellow")

    # ------------------------------------------------------------------ #
    # Mouse interaction (logic split for headless testing)
    # ------------------------------------------------------------------ #
    def _bind_events(self):
        iren = self.plotter.iren.interactor
        iren.AddObserver(vtk.vtkCommand.LeftButtonPressEvent,
                         self._on_left_down, 1.0)
        iren.AddObserver(vtk.vtkCommand.LeftButtonReleaseEvent,
                         self._on_left_up, 1.0)
        iren.AddObserver(vtk.vtkCommand.MouseMoveEvent,
                         self._on_mouse_move, 1.0)

    def _on_left_down(self, iren, _event):
        self.dragging = True
        self.last_xy = tuple(int(v) for v in iren.GetEventPosition())
        try:
            self.kernel.begin_stroke()
            self.apply_at_cursor(iren)
        except Exception as exc:
            self.report_error(exc)
            self.dragging = False

    def _on_left_up(self, _iren, _event):
        if self.dragging:
            self.kernel.end_stroke()
        self.dragging = False
        self.last_xy = None

    def _on_mouse_move(self, iren, _event):
        xy = tuple(int(v) for v in iren.GetEventPosition())
        self.last_xy = xy
        if self.dragging:
            self.apply_at_cursor(iren)

    def apply_at_cursor(self, iren) -> bool:
        """Ray-cast from the cursor and strike; returns True on a hit."""
        if self.last_xy is None:
            return False
        ray = screen_to_ray(self.plotter, *self.last_xy)
        if ray is None:
            self.set_status("no ray at cursor")
            return False
        origin, direction = ray
        try:
            result = self.kernel.strike(
                origin, direction, pressure_from_interactor(iren))
        except Exception as exc:
            self.report_error(exc)
            return False
        if not result.hit:
            self.set_status("miss: no surface under cursor")
            return False
        self.mesh.mark_geometry_changed()
        self.refresh_mesh()
        self.set_status(
            f"{self.params.kind.value}: {len(result.affected)} verts, "
            f"|d|={result.displacement_norm:.4f}, r={self.params.radius:g}")
        return True

    def place_ring_at(self, x: int, y: int):
        ray = screen_to_ray(self.plotter, x, y)
        if ray is None or self.ring_actor is None:
            return
        hit = self.mesh.ray_cast(*ray)
        if not hit.hit:
            self.ring_actor.SetVisibility(False)
            return
        self.ring_actor.SetVisibility(True)
        self.ring_actor.SetPosition(*hit.point)
        self.ring_actor.SetUserTransform(ring_transform(hit.normal))

    def update_ring_geometry(self):
        if self.plotter is None or self.ring_actor is None:
            return
        position = self.ring_actor.GetPosition()
        transform = self.ring_actor.GetUserTransform()
        visible = self.ring_actor.GetVisibility()
        self.plotter.remove_actor(self.ring_actor)
        self.ring_actor = self.plotter.add_mesh(
            make_ring(self.params.radius), color="yellow", line_width=3,
            name="brush_ring", pickable=False, opacity=0.95)
        self.ring_actor.SetPosition(*position)
        if transform is not None:
            self.ring_actor.SetUserTransform(transform)
        self.ring_actor.SetVisibility(visible)

    # ------------------------------------------------------------------ #
    # Toolbar actions
    # ------------------------------------------------------------------ #
    def action_undo(self):
        self.set_status("undo: geometry restored" if self.kernel.undo()
                        else "nothing to undo")
        self.refresh_mesh()

    def action_redo(self):
        self.set_status("redo applied" if self.kernel.redo()
                        else "nothing to redo")
        self.refresh_mesh()

    def _output_path(self, suffix: str) -> str:
        return os.path.abspath(
            f"sculpt-{time.strftime('%Y%m%d-%H%M%S')}{suffix}")

    def action_save_mesh(self):
        path = self._output_path(".ply")
        try:
            self.mesh.save(path)
            self.set_status(f"saved mesh -> {path}")
        except Exception as exc:
            self.report_error(exc)

    def action_save_strokes(self):
        path = self._output_path("-strokes.json")
        try:
            self.kernel.save_strokes(path, meta={
                "brush": self.params.to_dict(),
                "vertices": self.mesh.n_vertices,
                "faces": len(self.mesh.faces)})
            self.set_status(
                f"saved {len(self.kernel.records)} stroke(s) -> {path}")
        except Exception as exc:
            self.report_error(exc)

    def action_replay(self):
        if not self.kernel.records:
            self.set_status("no strokes to replay")
            return
        try:
            records = [StrokeRecord.from_dict(r.to_dict())
                       for r in self.kernel.records]
            self.mesh.vertices = self.base_vertices.copy()
            self.mesh.mark_geometry_changed()
            replayer = SculptKernel(self.mesh, BrushParams())
            replayer.replay(records, verify=True)
            self.kernel = replayer
            self.refresh_mesh()
            self.set_status("replay verified and reproduced")
        except Exception as exc:
            self.report_error(exc)

    def action_load_pack(self, pack_dir: str | None = None,
                         asset_id: str | None = None) -> dict:
        """Load a real stroke asset into the canvas and replay it through the
        kernel. Geometry comes from the asset's PLY/npy, strokes from its
        JSON; nothing here is a canned vertex array.

        Headless callers pass ``pack_dir``/``asset_id`` directly. In an
        interactive session a directory chooser opens when they are omitted.
        """
        from .strokepack import load_pack, load_asset_strokes, PACK_MANIFEST
        if pack_dir is None:
            pack_dir = self._choose_directory()
            if not pack_dir:
                self.set_status("load pack cancelled")
                return {"loaded": False}
        try:
            manifest = load_pack(pack_dir)  # refuses unclaimed scan assets
            if asset_id is None:
                asset_id = next(
                    a["asset_id"] for a in manifest["assets"]
                    if a["release_status"] == "released")
            entry = next(a for a in manifest["assets"]
                         if a["asset_id"] == asset_id)
            if entry["release_status"] != "released":
                raise PermissionError(
                    f"asset {asset_id} is {entry['release_status']}: "
                    "an operator must claim the scan connections first")
            asset_dir = os.path.join(pack_dir, asset_id)
            source_mesh = MeshData.load(
                os.path.join(asset_dir, entry["mesh_file"]))
            base = np.load(os.path.join(
                asset_dir, entry["base_vertices_file"]))
            records = load_asset_strokes(pack_dir, asset_id)

            # Swap the canvas geometry for the asset's pristine mesh, then
            # drive the real kernel so the displayed surface is the actual
            # replayed deformation, not a pre-baked array.
            self.mesh.vertices = base.copy()
            self.mesh.faces = source_mesh.faces.copy()
            self.mesh.invalidate_topology_cache()
            self.mesh.mark_geometry_changed()
            self.base_vertices = base.copy()
            self.params = BrushParams(**entry["params"])
            kernel = SculptKernel(self.mesh, self.params)
            kernel.replay(records, verify=True)
            self.kernel = kernel
            moved = int((np.linalg.norm(
                self.mesh.vertices - self.base_vertices, axis=1) > 1e-12).sum())
            self.refresh_mesh()
            self.set_status(
                f"loaded {asset_id}: {len(records)} stroke(s), "
                f"{moved} vertices displaced by the real kernel")
            return {"loaded": True, "asset_id": asset_id,
                    "moved_vertices": moved,
                    "strokes": len(records)}
        except Exception as exc:
            self.report_error(exc)
            return {"loaded": False, "error": str(exc)}

    def _choose_directory(self) -> str | None:
        try:
            from vtkmodules.vtkInteractionUI import vtkDirectoryDialog  # noqa
        except Exception:
            pass
        # PyVista/VTK have no portable native folder dialog; fall back to the
        # bundled pack relative to the repository, or a Tk chooser when present.
        default = os.path.abspath(os.path.join(
            os.path.dirname(__file__), os.pardir, "assets", "stroke_pack"))
        if os.path.isfile(os.path.join(default, "manifest.json")):
            return default
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk(); root.withdraw()
            return filedialog.askdirectory() or None
        except Exception:
            self.set_status(f"no pack chooser available; use {default}")
            return None

    # ------------------------------------------------------------------ #
    def run(self):
        self.build()
        self.plotter.add_key_event("u", self.action_undo)
        self.plotter.add_key_event("r", self.action_redo)
        self.plotter.show()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        mesh = MeshData.load(argv[0])
        title = f"Sculpt Canvas - {os.path.basename(argv[0])}"
    else:
        from .test_meshes import thin_shell_ear
        mesh = thin_shell_ear()
        title = "Sculpt Canvas - thin shell with ear tab"
    SculptCanvas(mesh, title=title).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
