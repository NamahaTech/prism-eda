"""Image interchange contracts: atomic imports, oriented pixels, explicit loss."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps

from ..exchange import safe_path, write_json
from ..models import Annotation, Episode, Stream

if TYPE_CHECKING:
    from ..project import AnnotationProject


def image_records(
    root: Path,
    name: str,
    width: int | None = None,
    height: int | None = None,
    split: str = "unassigned",
) -> list[dict[str, Any]]:
    path = safe_path(root, name)
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("Animated images are not supported by image interchange")
        # External formats normally refer to stored pixels. Reject ambiguous EXIF
        # rather than silently moving the user's labels to another image plane.
        if im.getexif().get(274, 1) != 1:
            raise ValueError("Normalize EXIF orientation and labels before importing")
        w, h = im.size
    if (width is not None and width != w) or (height is not None and height != h):
        raise ValueError(f"Declared dimensions do not match {name}")
    episode = Episode(name, 0, split=split)
    stream = Stream(episode.id, path.stem, str(path), kind="image", width=w, height=h)
    return [
        {"type": "episode", **asdict(episode)},
        {"type": "stream", **asdict(stream)},
    ]


def annotation(
    stream: dict[str, Any],
    kind: str,
    label: str,
    geometry: dict[str, Any],
    attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(label, str) or not label:
        raise ValueError("Imported image labels must be nonempty strings")
    return {
        "type": "annotation",
        **asdict(
            Annotation(
                stream["episode_id"],
                kind,
                0,
                0,
                label=label,
                stream_id=stream["id"],
                geometry=geometry,
                attributes=attributes or {},
                origin="imported",
            )
        ),
    }


def commit(
    project: AnnotationProject, records: list[dict[str, Any]], revision: int
) -> list[str]:
    project.edit(records, expected_revision=revision)
    return [r["id"] for r in records if r["type"] == "episode"]


def prepare(
    project: AnnotationProject,
    kinds: set[str],
    allow_lossy: bool,
    episode_ids: list[str] | None = None,
    *,
    preserved_attributes: frozenset[str] = frozenset(),
) -> tuple[
    dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]
]:
    snapshot = project.snapshot()
    records = snapshot["records"]
    if episode_ids is not None:
        known = {r["id"] for r in records if r["type"] == "episode"}
        if not set(episode_ids) <= known:
            raise ValueError("Unknown selected episode")
        records = [
            r
            for r in records
            if (r["id"] if r["type"] == "episode" else r["episode_id"]) in episode_ids
        ]
        snapshot["records"] = records
    streams = [r for r in records if r["type"] == "stream"]
    if not streams or any(s["kind"] != "image" for s in streams):
        raise ValueError(
            "Image interchange requires image-only episodes; "
            "select images explicitly. Video frame extraction is not implicit."
        )
    stream_ids = {s["id"] for s in streams}
    accepted, losses = [], []
    for a in (r for r in records if r["type"] == "annotation"):
        if a["kind"] not in kinds or a["stream_id"] not in stream_ids:
            losses.append(
                {"id": a["id"], "reason": "unsupported kind or no image binding"}
            )
            continue
        if a["status"] != "annotated" or a["attributes"].get("outside"):
            losses.append(
                {
                    "id": a["id"],
                    "reason": "uncertain, negative or outside annotation omitted",
                }
            )
            continue
        if not a["label"]:
            raise ValueError("Interchange shapes require a nonempty class label")
        if (
            any(a[k] for k in ("parent_id", "object_id", "text"))
            or set(a["attributes"]) - preserved_attributes
        ):
            losses.append(
                {
                    "id": a["id"],
                    "reason": "relationships/text/attributes retained only "
                    "in native sidecar",
                }
            )
        accepted.append(a)
    for e in (r for r in records if r["type"] == "episode"):
        if e["task"] or e["outcome"] != "unknown" or e["metadata"]:
            losses.append(
                {
                    "id": e["id"],
                    "reason": "episode semantics retained only in native sidecar",
                }
            )
    if losses and not allow_lossy:
        raise ValueError(
            f"Conversion would lose semantics for {len(losses)} records. "
            "Use allow_lossy=True to acknowledge the conversion report "
            "and native sidecar."
        )
    return snapshot, streams, accepted, losses


def write_images(stage: Path, streams: list[dict[str, Any]]) -> dict[str, str]:
    names = {}
    (stage / "images").mkdir()
    for s in streams:
        name = f"images/{s['id']}.png"
        with Image.open(s["path"]) as im:
            oriented = ImageOps.exif_transpose(im)
            if oriented.size != (s["width"], s["height"]):
                raise ValueError("Media dimensions changed since annotation")
            oriented.convert("RGB").save(stage / name)
        names[s["id"]] = name
    return names


def finish(
    stage: Path,
    snapshot: dict[str, Any],
    names: dict[str, str],
    losses: list[dict[str, str]],
    format_name: str,
) -> None:
    for r in snapshot["records"]:
        if r["type"] == "stream":
            r["path"] = names[r["id"]]
    write_json(
        stage / "project.json",
        {
            "schema_version": 1,
            "portable": True,
            "coordinate_space": "display_pixels",
            "time_unit": "seconds",
            "interval_convention": "[start,end)",
            **snapshot,
        },
    )
    write_json(
        stage / "conversion-report.json",
        {
            "format": format_name,
            "revision": snapshot["revision"],
            "losses": losses,
            "media": "EXIF-oriented RGB PNG copies; originals unchanged",
            "split_assignments": {
                r["id"]: r["split"]
                for r in snapshot["records"]
                if r["type"] == "episode"
            },
            "sidecar": "project.json retains native semantics; "
            "standard trainers do not read it",
        },
    )
