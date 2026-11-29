"""Command-line driver: run sculpting strokes headlessly and verify replay.

Examples
--------
    python -m sculpt.cli demo --outdir ./out
    python -m sculpt.cli sculpt mesh.ply --strokes strokes.json --mesh-out out.ply
    python -m sculpt.cli replay mesh.ply --strokes strokes.json --verify
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .brush import BrushKind, BrushParams, Neighborhood
from .kernel import SculptKernel
from .mesh import MeshData
from .stroke import load_strokes


def _demo_kernel(scene: str) -> tuple[SculptKernel, MeshData]:
    from . import test_meshes as tm
    if scene == "ear":
        mesh = tm.thin_shell_ear()
        origin = np.array([4.35, 1.5, 5.0])
        params = BrushParams(radius=0.4, strength=0.15)
    elif scene == "slit":
        mesh, lm = tm.slit_shell()
        origin = np.array([2.0, lm["slit_high"] + 0.05, 10.0])
        params = BrushParams(radius=0.6, strength=0.1,
                             neighborhood=Neighborhood.GEODESIC)
    else:
        mesh = tm.uv_sphere()
        origin = np.array([0.0, 0.0, 8.0])
        params = BrushParams(radius=0.4, strength=0.25)
    return SculptKernel(mesh, params), mesh, origin


def run_demo(outdir: str, scene: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    kernel, mesh, origin = _demo_kernel(scene)
    base = mesh.vertices.copy()

    # a multi-strike stroke plus a smoothing stroke
    kernel.begin_stroke()
    for i in range(6):
        shifted = origin + np.array([0.06 * i, 0.0, 0.0])
        result = kernel.strike(shifted, np.array([0, 0, -1.0]),
                               pressure=0.7 + 0.05 * i)
        if not result.hit:
            raise RuntimeError(f"demo strike {i} missed the surface")
    kernel.end_stroke()
    kernel.params.kind = BrushKind.SMOOTH
    kernel.begin_stroke()
    kernel.strike(origin, np.array([0, 0, -1.0]), pressure=1.0)
    kernel.end_stroke()

    moved = int((np.linalg.norm(mesh.vertices - base, axis=1) > 1e-12).sum())
    mesh_path = os.path.join(outdir, f"{scene}-sculpted.ply")
    stroke_path = os.path.join(outdir, f"{scene}-strokes.json")
    mesh.save(mesh_path)
    kernel.save_strokes(stroke_path, meta={"scene": scene})

    # independent replay on a pristine copy must reproduce the geometry
    fresh_mesh, fresh_origin = _demo_kernel(scene)[1:]
    replayer = SculptKernel(fresh_mesh, BrushParams())
    replayer.replay(load_strokes(stroke_path), verify=True)
    max_err = float(np.abs(fresh_mesh.vertices - mesh.vertices).max())

    report = {
        "scene": scene,
        "vertices": mesh.n_vertices,
        "faces": int(len(mesh.faces)),
        "strokes": len(kernel.records),
        "strikes": sum(len(r.strikes) for r in kernel.records),
        "moved_vertices": moved,
        "replay_max_abs_error": max_err,
        "mesh_out": os.path.abspath(mesh_path),
        "strokes_out": os.path.abspath(stroke_path),
    }
    print(json.dumps(report, indent=2))
    if max_err > 1e-9:
        raise SystemExit(f"replay verification failed: {max_err:.2e}")


def run_sculpt(mesh_path: str, strokes_path: str, mesh_out: str) -> None:
    mesh = MeshData.load(mesh_path)
    records = load_strokes(strokes_path)
    kernel = SculptKernel(mesh, BrushParams())
    kernel.replay(records, verify=True)
    mesh.save(mesh_out)
    print(f"applied {len(records)} stroke(s); saved {mesh_out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run a built-in headless sculpting demo")
    demo.add_argument("--outdir", default="./sculpt-output")
    demo.add_argument("--scene", choices=["ear", "slit", "sphere"],
                      default="ear")

    sculpt = sub.add_parser("sculpt", help="apply recorded strokes to a mesh")
    sculpt.add_argument("mesh")
    sculpt.add_argument("--strokes", required=True)
    sculpt.add_argument("--mesh-out", required=True)

    replay = sub.add_parser("replay", help="verify recorded strokes replay")
    replay.add_argument("mesh")
    replay.add_argument("--strokes", required=True)
    replay.add_argument("--verify", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "demo":
        run_demo(args.outdir, args.scene)
    elif args.command == "sculpt":
        run_sculpt(args.mesh, args.strokes, args.mesh_out)
    else:
        mesh = MeshData.load(args.mesh)
        kernel = SculptKernel(mesh, BrushParams())
        kernel.replay(load_strokes(args.strokes), verify=args.verify)
        print("replay OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
