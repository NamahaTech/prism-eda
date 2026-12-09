"""Versioned, provider-neutral annotation records. Times are episode seconds."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

SCHEMA_VERSION = 1
SPATIAL_KINDS = frozenset({"box", "rotated_box", "polygon", "mask", "keypoints", "ocr"})
KINDS = SPATIAL_KINDS | {"classification", "task", "segment", "event", "caption", "qa"}


def new_id() -> str:
    return uuid4().hex


def finite(value: Any, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return float(value)


@dataclass(frozen=True)
class Episode:
    name: str
    duration: float
    id: str = field(default_factory=new_id)
    task: str = ""
    split: str = "unassigned"
    outcome: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Stream:
    episode_id: str
    name: str
    path: str
    kind: str = "video"
    id: str = field(default_factory=new_id)
    width: int = 0
    height: int = 0
    # episode_time = source_time * clock_scale + offset
    offset: float = 0.0
    clock_scale: float = 1.0
    duration: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Object:
    episode_id: str
    name: str
    category: str = ""
    id: str = field(default_factory=new_id)


@dataclass(frozen=True)
class Annotation:
    episode_id: str
    kind: str
    start: float
    end: float
    label: str = ""
    id: str = field(default_factory=new_id)
    stream_id: str | None = None
    object_id: str | None = None
    parent_id: str | None = None
    # Spatial keyframes use display-oriented pixel coordinates, never raw EXIF.
    geometry: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "annotated"
    origin: str = "human"


Record = Episode | Stream | Object | Annotation
RECORD_TYPES = {
    "episode": Episode,
    "stream": Stream,
    "object": Object,
    "annotation": Annotation,
}


def record_dict(record: Record) -> dict[str, Any]:
    return asdict(record)


def validate_geometry(annotation: Annotation, stream: Stream) -> None:
    """Validate pixels against the explicitly declared displayed image plane."""
    g = annotation.geometry
    width, height = stream.width, stream.height
    if width <= 0 or height <= 0:
        raise ValueError("Spatial annotations require positive stream dimensions")

    def point(p: Any) -> None:
        if not isinstance(p, list | tuple) or len(p) < 2:
            raise ValueError("A point must contain x and y")
        if not 0 <= finite(p[0], "x") <= width:
            raise ValueError("x is outside the displayed image")
        if not 0 <= finite(p[1], "y") <= height:
            raise ValueError("y is outside the displayed image")

    if annotation.kind in {"box", "ocr", "rotated_box"}:
        x, y = finite(g.get("x"), "x", 0), finite(g.get("y"), "y", 0)
        w = finite(g.get("width"), "width", 0)
        h = finite(g.get("height"), "height", 0)
        if w == 0 or h == 0 or x + w > width or y + h > height:
            raise ValueError("Box must have positive area inside the image")
        if annotation.kind == "rotated_box":
            angle = math.radians(finite(g.get("angle", 0), "angle"))
            for dx, dy in (
                (-w / 2, -h / 2),
                (w / 2, -h / 2),
                (w / 2, h / 2),
                (-w / 2, h / 2),
            ):
                point(
                    [
                        x + w / 2 + dx * math.cos(angle) - dy * math.sin(angle),
                        y + h / 2 + dx * math.sin(angle) + dy * math.cos(angle),
                    ]
                )
    elif annotation.kind in {"polygon", "keypoints"}:
        points = g.get("points", [])
        if not isinstance(points, list) or len(points) < (
            3 if annotation.kind == "polygon" else 1
        ):
            raise ValueError("Not enough points")
        for p in points:
            point(p)
            if annotation.kind == "keypoints" and len(p) > 2 and p[2] not in (0, 1, 2):
                raise ValueError("Keypoint visibility must be 0, 1, or 2")
        if annotation.kind == "polygon":
            area = sum(
                p[0] * q[1] - q[0] * p[1]
                for p, q in zip(points, points[1:] + points[:1])
            )
            if abs(area) < 1e-9:
                raise ValueError("Polygon must have nonzero area")
        for edge in g.get("edges", []):
            if len(edge) != 2 or any(
                type(i) is not int or not 0 <= i < len(points) for i in edge
            ):
                raise ValueError("Skeleton edges must reference existing points")
        if annotation.kind == "keypoints":
            names = g.get("names")
            if names is not None and (
                not isinstance(names, list)
                or len(names) != len(points)
                or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError("Skeleton names must be unique and match points")
            if "bbox" in g:
                box = g["bbox"]
                if not isinstance(box, list) or len(box) != 4:
                    raise ValueError("Pose bbox must be [x,y,width,height]")
                validate_geometry(
                    Annotation(
                        annotation.episode_id,
                        "box",
                        0,
                        0,
                        geometry=dict(zip(("x", "y", "width", "height"), box)),
                    ),
                    stream,
                )
            if "flip_idx" in g and (
                not isinstance(g["flip_idx"], list)
                or any(type(i) is not int for i in g["flip_idx"])
                or sorted(g["flip_idx"]) != list(range(len(points)))
            ):
                raise ValueError("flip_idx must be a permutation of point indices")
            if "instance_geometry" in g:
                instance = g["instance_geometry"]
                if instance.get("kind") not in {"mask", "polygon"}:
                    raise ValueError("Pose instance geometry must be mask or polygon")
                validate_geometry(
                    Annotation(
                        annotation.episode_id,
                        instance["kind"],
                        0,
                        0,
                        geometry=instance["geometry"],
                    ),
                    stream,
                )
    elif annotation.kind == "mask":
        # Row-major alternating background/foreground runs, starting with background.
        counts = g.get("counts")
        if g.get("size") != [height, width] or g.get("order") != "C":
            raise ValueError("Mask must declare displayed [height, width] and C order")
        if (
            not isinstance(counts, list)
            or not counts
            or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != width * height
        ):
            raise ValueError("Mask runs must cover the complete displayed image")
        if not sum(counts[1::2]):
            raise ValueError("Mask must contain foreground pixels")
