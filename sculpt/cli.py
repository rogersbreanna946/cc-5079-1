"""Command-line driver: run sculpting strokes headlessly and verify replay.

Examples
--------
    python -m sculpt.cli demo --outdir ./out
    python -m sculpt.cli sculpt mesh.ply --strokes strokes.json --mesh-out out.ply
    python -m sculpt.cli replay mesh.ply --strokes strokes.json --verify
    python -m sculpt.cli pack build --outdir assets/stroke_pack
    python -m sculpt.cli pack verify --pack assets/stroke_pack
    python -m sculpt.cli pack claim --pack assets/stroke_pack --pairs 0,12 12,47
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


def run_pack(command: str, args: argparse.Namespace) -> int:
    from . import build_pack, strokepack, validate
    if command == "build":
        manifest = build_pack.build_pack(args.pack, render=not args.no_render)
        released = [a["asset_id"] for a in manifest["assets"]
                    if a["release_status"] == "released"]
        print(json.dumps({"pack": os.path.abspath(args.pack),
                          "assets": len(manifest["assets"]),
                          "released": len(released),
                          "unclaimed": len(manifest["assets"]) - len(released)},
                         indent=2))
        return 0
    if command == "verify":
        report = validate.verify_pack(
            args.pack, require_claims=args.require_claims)
        print(json.dumps({"pack_passed": report["pack_passed"],
                          "released": report["released_asset_count"],
                          "withheld": report["withheld_assets"],
                          "failed": report["failed_assets"]}, indent=2))
        return 0
    if command == "claim":
        pairs = [[int(x) for x in p.split(",")] for p in args.pairs]
        entry = strokepack.claim_scan_connections(
            args.pack, pairs, operator=args.operator)
        print(json.dumps({"asset": entry["asset_id"],
                          "release_status": entry["release_status"],
                          "claimed_pairs": pairs}, indent=2))
        return 0
    if command == "list":
        with open(os.path.join(args.pack, strokepack.PACK_MANIFEST),
                  encoding="utf-8") as fh:
            manifest = json.load(fh)
        for asset in manifest["assets"]:
            print(f"{asset['asset_id']:28s} {asset['release_status']:10s} "
                  f"{asset.get('purpose', '-')}")
        return 0
    raise SystemExit(f"unknown pack command: {command}")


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

    pack = sub.add_parser("pack", help="stroke-asset pack operations")
    psub = pack.add_subparsers(dest="pack_command", required=True)

    pbuild = psub.add_parser("build", help="build the replayable asset pack")
    pbuild.add_argument("--outdir", dest="pack", default="assets/stroke_pack")
    pbuild.add_argument("--no-render", action="store_true")

    pverify = psub.add_parser("verify", help="validate every released asset")
    pverify.add_argument("--pack", default="assets/stroke_pack")
    pverify.add_argument("--require-claims", action="store_true",
                         help="fail if any scan-only asset is unclaimed")

    pclaim = psub.add_parser("claim", help="claim scan-only connections")
    pclaim.add_argument("--pack", default="assets/stroke_pack")
    pclaim.add_argument("--pairs", nargs="+", required=True,
                        help="vertex pairs as a,b (e.g. 0,12 12,47)")
    pclaim.add_argument("--operator", default="unknown-operator")

    plist = psub.add_parser("list", help="list pack assets and status")
    plist.add_argument("--pack", default="assets/stroke_pack")

    args = parser.parse_args(argv)
    if args.command == "demo":
        run_demo(args.outdir, args.scene)
    elif args.command == "sculpt":
        run_sculpt(args.mesh, args.strokes, args.mesh_out)
    elif args.command == "replay":
        mesh = MeshData.load(args.mesh)
        kernel = SculptKernel(mesh, BrushParams())
        kernel.replay(load_strokes(args.strokes), verify=args.verify)
        print("replay OK")
    else:
        return run_pack(args.pack_command, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
