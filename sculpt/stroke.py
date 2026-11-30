"""Stroke recording: every strike stores affected points and parameters,
so strokes can be replayed deterministically and undone geometrically."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict

from .brush import BrushParams


@dataclass
class Strike:
    """One brush stamp along a drag (a single ray hit + pressure)."""

    origin: list[float]
    direction: list[float]
    pressure: float = 1.0
    affected_vertices: list[int] = field(default_factory=list)
    displacement_norm: float = 0.0  # total |delta| applied, for verification
    t: float = 0.0                  # sampling time along the stroke [s]
    radius: float | None = None     # declared world radius at this stamp

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Strike":
        return cls(origin=list(d["origin"]), direction=list(d["direction"]),
                   pressure=float(d.get("pressure", 1.0)),
                   affected_vertices=list(d.get("affected_vertices", [])),
                   displacement_norm=float(d.get("displacement_norm", 0.0)),
                   t=float(d.get("t", 0.0)),
                   radius=(None if d.get("radius") is None
                           else float(d["radius"])))


@dataclass
class StrokeRecord:
    params: BrushParams
    strikes: list[Strike] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"params": self.params.to_dict(),
                "strikes": [s.to_dict() for s in self.strikes]}

    @classmethod
    def from_dict(cls, d: dict) -> "StrokeRecord":
        return cls(params=BrushParams.from_dict(d["params"]),
                   strikes=[Strike.from_dict(s) for s in d.get("strikes", [])])


def save_strokes(path: str, records: list[StrokeRecord], meta: dict | None = None) -> None:
    payload = {"meta": meta or {},
               "strokes": [r.to_dict() for r in records]}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def load_strokes(path: str) -> list[StrokeRecord]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return [StrokeRecord.from_dict(d) for d in payload["strokes"]]
