"""Brush declarations: world-space range, pressure and falloff."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class BrushKind(str, Enum):
    PULL_PUSH = "pull_push"  # explicit geometric semantic: normal displacement
    SMOOTH = "smooth"        # explicit geometric semantic: Laplacian relaxation


class Neighborhood(str, Enum):
    GEODESIC = "geodesic"    # follows the hit surface (default; thin shells)
    EUCLIDEAN = "euclidean"  # straight-line ball


@dataclass
class BrushParams:
    kind: BrushKind = BrushKind.PULL_PUSH
    radius: float = 0.5                # declared world-space radius
    strength: float = 0.25             # max displacement / world unit per strike
    falloff: str = "smoothstep"        # "smoothstep" or "linear"
    neighborhood: Neighborhood = Neighborhood.GEODESIC
    direction_sign: float = 1.0        # +1 push outward, -1 pull inward
    backface_angle_deg: float = 90.0   # reject vertices facing away beyond this

    def __post_init__(self):
        if isinstance(self.kind, str):
            self.kind = BrushKind(self.kind)
        if isinstance(self.neighborhood, str):
            self.neighborhood = Neighborhood(self.neighborhood)
        self.validate()

    def validate(self) -> "BrushParams":
        if not isinstance(self.kind, BrushKind):
            self.kind = BrushKind(self.kind)
        if not isinstance(self.neighborhood, Neighborhood):
            self.neighborhood = Neighborhood(self.neighborhood)
        if self.radius <= 0:
            raise ValueError("brush radius must be positive")
        if self.strength < 0:
            raise ValueError("brush strength must be non-negative")
        if not 0.0 <= float(self.backface_angle_deg) <= 180.0:
            raise ValueError("backface_angle_deg must lie in [0, 180]")
        self.direction_sign = 1.0 if self.direction_sign >= 0 else -1.0
        return self

    def to_dict(self) -> dict:
        return {"kind": self.kind.value, "radius": self.radius,
                "strength": self.strength, "falloff": self.falloff,
                "neighborhood": self.neighborhood.value,
                "direction_sign": self.direction_sign,
                "backface_angle_deg": self.backface_angle_deg}

    @classmethod
    def from_dict(cls, d: dict) -> "BrushParams":
        return cls(**d)

    def falloff_weights(self, distances: np.ndarray) -> np.ndarray:
        """Spatial attenuation on [0, radius] -> [0, 1]."""
        t = np.clip(np.asarray(distances, dtype=np.float64) / self.radius, 0.0, 1.0)
        if self.falloff == "linear":
            return 1.0 - t
        smooth = t * t * (3.0 - 2.0 * t)
        return 1.0 - smooth
