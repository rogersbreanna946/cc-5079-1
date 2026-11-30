"""Three-dimensional local surface sculpting toolkit."""

from .brush import BrushKind, BrushParams, Neighborhood
from .kernel import SculptKernel, StrikeResult
from .mesh import MeshData, RayHit
from .stroke import StrokeRecord, Strike, load_strokes, save_strokes
from .strokepack import (Trajectory, build_stroke_asset, claim_scan_connections,
                         geodesic_path, load_asset_strokes, load_pack,
                         sample_geodesic_polyline)

__all__ = [
    "BrushKind", "BrushParams", "Neighborhood", "SculptKernel",
    "StrikeResult", "MeshData", "RayHit", "StrokeRecord", "Strike",
    "load_strokes", "save_strokes", "Trajectory", "build_stroke_asset",
    "claim_scan_connections", "geodesic_path", "load_asset_strokes",
    "load_pack", "sample_geodesic_polyline",
]
