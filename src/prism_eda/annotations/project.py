"""The annotation session API, shared by Python callers and the local editor."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import (
    KINDS,
    RECORD_TYPES,
    SPATIAL_KINDS,
    Annotation,
    Episode,
    Object,
    Record,
    Stream,
    finite,
    validate_geometry,
)
from .store import Store


def validate_records(records: list[dict[str, Any]]) -> None:
    """Validate a complete episode graph before any edit becomes durable."""
    indexed = {r["id"]: r for r in records}
    if len(indexed) != len(records):
        raise ValueError("Duplicate record IDs")
    stream_names: set[tuple[str, str]] = set()
    keyframes: set[tuple[Any, ...]] = set()
    for r in records:
        kind = r["type"]
        if kind not in RECORD_TYPES:
            raise ValueError(f"Unknown record type: {kind}")
        # Constructor validation rejects unknown fields, including API typos.
        RECORD_TYPES[kind](**{k: v for k, v in r.items() if k != "type"})
        for key in ("name", "label", "text", "task", "category", "split"):
            if key in r and not isinstance(r[key], str):
                raise ValueError(f"{key} must be text")
        for key in ("metadata", "attributes", "geometry"):
            if key in r and not isinstance(r[key], dict):
                raise ValueError(f"{key} must be an object")
        if not isinstance(r["id"], str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}", r["id"]
        ):
            raise ValueError("Record ID must contain 1–128 letters, digits, '_' or '-'")
        if kind == "episode":
            if not isinstance(r["name"], str) or not r["name"].strip():
                raise ValueError("Episode needs a name")
            finite(r["duration"], "duration", 0)
            if r["outcome"] not in {"unknown", "success", "failure", "uncertain"}:
                raise ValueError("Unknown episode outcome")
            continue
        episode = indexed.get(r["episode_id"])
        if not episode or episode["type"] != "episode":
            raise ValueError("Record references a missing episode")
        if kind == "stream":
            identity = (r["episode_id"], r["name"])
            if identity in stream_names:
                raise ValueError("Camera/stream names must be unique within an episode")
            stream_names.add(identity)
            if r["kind"] not in {"video", "image", "telemetry"}:
                raise ValueError("Supported streams: video, image, telemetry")
            if not Path(r["path"]).is_absolute():
                raise ValueError("Stream path must be an absolute local path")
            finite(r["offset"], "offset")
            if finite(r["clock_scale"], "clock_scale", 0) == 0:
                raise ValueError("clock_scale must be positive")
            finite(r["duration"], "duration", 0)
            for key in ("width", "height"):
                if type(r[key]) is not int or r[key] < 0:
                    raise ValueError("Stream dimensions must be nonnegative integers")
            if r["kind"] in {"video", "image"} and not (r["width"] and r["height"]):
                raise ValueError("Visual streams need dimensions")
            continue
        if kind == "object":
            if not r["name"]:
                raise ValueError("Object needs a name")
            continue
        annotation = Annotation(**{k: v for k, v in r.items() if k != "type"})
        if annotation.kind not in KINDS:
            raise ValueError(f"Unknown annotation kind: {annotation.kind}")
        start = finite(annotation.start, "start", 0)
        end = finite(annotation.end, "end", 0)
        if start > end or end > episode["duration"] + 1e-8:
            raise ValueError("Annotation must fit inside its episode")
        if annotation.kind == "event" and start != end:
            raise ValueError("An event marks an instant: start must equal end")
        if annotation.kind in {"task", "segment"} and start == end:
            raise ValueError("Activities must have a positive duration")
        if annotation.status not in {"annotated", "uncertain", "negative"}:
            raise ValueError("Unknown annotation status")
        if annotation.origin not in {"human", "imported", "interpolated"}:
            raise ValueError("Unknown annotation origin")
        for field, target_type in (
            ("stream_id", "stream"),
            ("object_id", "object"),
            ("parent_id", "annotation"),
        ):
            target = r.get(field)
            if target is not None and (
                target not in indexed
                or indexed[target]["type"] != target_type
                or indexed[target]["episode_id"] != r["episode_id"]
            ):
                raise ValueError(f"{field} must reference the same episode")
        if annotation.parent_id:
            parent = indexed[annotation.parent_id]
            if parent["kind"] not in {"task", "segment"}:
                raise ValueError("Parent must be a task or segment")
            if not parent["start"] <= start <= end <= parent["end"]:
                raise ValueError("Child interval must fit inside its parent")
            seen = {annotation.id}
            ancestor: str | None = annotation.parent_id
            while ancestor:
                if ancestor in seen:
                    raise ValueError("Annotation hierarchy contains a cycle")
                seen.add(ancestor)
                ancestor = indexed[ancestor].get("parent_id")
        for field in ("actor_id", "target_id"):
            target = annotation.attributes.get(field)
            if target is not None and (
                target not in indexed
                or indexed[target]["type"] != "object"
                or indexed[target]["episode_id"] != r["episode_id"]
            ):
                raise ValueError(f"{field} must reference an object in this episode")
        if annotation.kind == "qa" and not (
            annotation.attributes.get("question") and annotation.text
        ):
            raise ValueError("Q&A needs a question attribute and answer text")
        if annotation.kind in SPATIAL_KINDS:
            if not annotation.stream_id:
                raise ValueError("Spatial annotation needs a stream")
            stream = indexed[annotation.stream_id]
            if stream["kind"] == "telemetry":
                raise ValueError("Cannot draw geometry on telemetry")
            if stream["kind"] == "video" and start != end:
                raise ValueError("Video geometry is a timestamped keyframe")
            if stream["kind"] == "video" and not (
                0
                <= (start - stream["offset"]) / stream["clock_scale"]
                < stream["duration"]
            ):
                raise ValueError("Keyframe falls outside this camera recording")
            validate_geometry(
                annotation, Stream(**{k: v for k, v in stream.items() if k != "type"})
            )
            if annotation.object_id:
                keyframe = (
                    annotation.object_id,
                    annotation.stream_id,
                    annotation.kind,
                    start,
                )
                if keyframe in keyframes:
                    raise ValueError("Duplicate object keyframe at this timestamp")
                keyframes.add(keyframe)


class AnnotationProject:
    """An explicitly persistent local annotation project. No network operations."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self._store = Store(self.root / "annotations.sqlite3")

    @classmethod
    def create(cls, root: str | Path) -> AnnotationProject:
        root = Path(root).expanduser().resolve()
        Store.create(root / "annotations.sqlite3")
        return cls(root)

    @classmethod
    def open(cls, root: str | Path) -> AnnotationProject:
        return cls(root)

    @property
    def revision(self) -> int:
        with self._store.connect() as db:
            return self._store.revision(db)

    def records(
        self, kind: str | None = None, episode_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._store.connect() as db:
            return self._store.rows(db, kind, episode_id)

    def snapshot(self, episode_id: str | None = None) -> dict[str, Any]:
        with self._store.connect() as db:
            return {
                "revision": self._store.revision(db),
                "records": self._store.rows(db, episode_id=episode_id),
            }

    def get(self, record_id: str) -> dict[str, Any]:
        with self._store.connect() as db:
            row = db.execute(
                "SELECT kind,payload FROM records WHERE id=?", (record_id,)
            ).fetchone()
        if row is None:
            raise KeyError(record_id)
        return {"type": row[0], **json.loads(row[1])}

    def put(self, record: Record, *, expected_revision: int | None = None) -> str:
        name = next(k for k, t in RECORD_TYPES.items() if isinstance(record, t))
        self.edit(
            [{"type": name, **asdict(record)}], expected_revision=expected_revision
        )
        return record.id

    def edit(
        self,
        records: list[dict[str, Any]],
        *,
        delete: tuple[str, ...] = (),
        expected_revision: int | None = None,
    ) -> None:
        """Apply a batch as one undoable transaction; never partially import a batch."""
        if len({r["id"] for r in records}) != len(records):
            raise ValueError("Duplicate IDs in edit")
        if {r["id"] for r in records}.intersection(delete):
            raise ValueError("Cannot update and delete the same record")
        with self._store.connect(write=True) as db:
            self._store.check_revision(db, expected_revision)
            changes = []
            episode_ids = set()
            for record in records + [{"id": i} for i in delete]:
                row = db.execute(
                    "SELECT kind,payload FROM records WHERE id=?", (record["id"],)
                ).fetchone()
                before = {"type": row[0], **json.loads(row[1])} if row else None
                after = record if record["id"] not in delete else None
                if after is None and before is None:
                    raise KeyError(record["id"])
                if (
                    before
                    and after
                    and (
                        before["type"] != after["type"]
                        or before.get("episode_id") != after.get("episode_id")
                    )
                ):
                    raise ValueError("Record type and episode identity are immutable")
                value = after or before
                assert value is not None
                episode_ids.add(value.get("episode_id", value["id"]))
                changes.append({"id": record["id"], "before": before, "after": after})
            affected = {
                r["id"]: r
                for eid in episode_ids
                for r in self._store.rows(db, episode_id=eid)
            }
            for change in changes:
                if change["after"] is None:
                    affected.pop(change["id"], None)
                else:
                    affected[change["id"]] = change["after"]
            validate_records(list(affected.values()))
            if changes:
                self._store.commit_changes(db, changes)

    def delete(self, record_id: str, *, expected_revision: int | None = None) -> None:
        self.edit([], delete=(record_id,), expected_revision=expected_revision)

    def undo(self, *, expected_revision: int | None = None) -> bool:
        return self._store.travel(False, expected_revision)

    def redo(self, *, expected_revision: int | None = None) -> bool:
        return self._store.travel(True, expected_revision)

    def add_episode(self, name: str, duration: float, **kwargs: Any) -> Episode:
        episode = Episode(name=name, duration=duration, **kwargs)
        self.put(episode)
        return episode

    def add_media(
        self,
        episode_id: str,
        path: str | Path,
        *,
        name: str | None = None,
        offset: float = 0,
        clock_scale: float = 1,
    ) -> Stream:
        from .media import inspect_media

        path = Path(path).expanduser().resolve(strict=True)
        info = inspect_media(path)
        stream = Stream(
            episode_id=episode_id,
            name=name or path.stem,
            path=str(path),
            offset=offset,
            clock_scale=clock_scale,
            **info,
        )
        self.put(stream)
        return stream

    def add_object(self, episode_id: str, name: str, category: str = "") -> Object:
        obj = Object(episode_id=episode_id, name=name, category=category)
        self.put(obj)
        return obj

    def profile(self) -> Any:
        from .quality import profile_annotations

        return profile_annotations(self)

    def export(self, destination: str | Path, *, copy_media: bool = False) -> Path:
        from .exchange import export_native

        return export_native(self, destination, copy_media=copy_media)

    def import_lerobot(
        self, source: str | Path, episodes: list[int] | None = None
    ) -> list[str]:
        from .lerobot import import_lerobot

        return import_lerobot(self, source, episodes=episodes)

    def export_lerobot(self, destination: str | Path, **kwargs: Any) -> Path:
        from .lerobot import export_lerobot

        return export_lerobot(self, destination, **kwargs)

    def serve(self, *, port: int = 0, open_browser: bool = True) -> Any:
        from .server import serve

        return serve(self, port=port, open_browser=open_browser)

    def import_images(
        self, source: str | Path, *, format: str, **kwargs: Any
    ) -> list[str]:
        """Atomically import COCO, YOLO or CVAT image labels; no remote access."""
        from .formats import import_coco, import_cvat, import_yolo

        adapters: dict[str, Callable[..., list[str]]] = {
            "coco": import_coco,
            "yolo": import_yolo,
            "cvat": import_cvat,
        }
        if format not in adapters:
            raise ValueError("Image format must be coco, yolo or cvat")
        return adapters[format](self, source, **kwargs)

    def export_images(
        self, destination: str | Path, *, format: str, **kwargs: Any
    ) -> Path:
        """Export image labels, a portable native sidecar and a loss report."""
        from .formats import export_coco, export_cvat, export_yolo

        adapters = {"coco": export_coco, "yolo": export_yolo, "cvat": export_cvat}
        if format not in adapters:
            raise ValueError("Image format must be coco, yolo or cvat")
        return adapters[format](self, destination, **kwargs)

    def import_cvat_video(self, source: str | Path, **kwargs: Any) -> list[str]:
        """Import CVAT tracks against an explicit local video_path."""
        from .formats.cvat_video import import_cvat_video

        return import_cvat_video(self, source, **kwargs)

    def export_cvat_video(self, destination: str | Path, **kwargs: Any) -> Path:
        """Export one video stream with exact frame timing and native sidecar."""
        from .formats.cvat_video import export_cvat_video

        return export_cvat_video(self, destination, **kwargs)
