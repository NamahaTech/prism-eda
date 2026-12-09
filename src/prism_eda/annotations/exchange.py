"""Explicit, atomic exports. Native archives retain the complete annotation graph."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .models import SCHEMA_VERSION

if TYPE_CHECKING:
    from .project import AnnotationProject


@contextmanager
def export_directory(destination: str | Path) -> Iterator[Path]:
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".annotation-export-", dir=destination.parent)
    )
    try:
        yield staging
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Dataset path escapes its root")
    return path


def export_native(
    project: AnnotationProject, destination: str | Path, *, copy_media: bool = False
) -> Path:
    snapshot = project.snapshot()
    with export_directory(destination) as stage:
        copied: dict[str, str] = {}
        for record in snapshot["records"]:
            if record["type"] != "stream" or not copy_media:
                continue
            source = Path(record["path"])
            if str(source) not in copied:
                relative = f"media/{len(copied):06d}{source.suffix}"
                (stage / "media").mkdir(exist_ok=True)
                shutil.copyfile(source, stage / relative)
                copied[str(source)] = relative
            record["path"] = copied[str(source)]
        write_json(
            stage / "project.json",
            {
                "schema_version": SCHEMA_VERSION,
                "coordinate_space": "display_pixels",
                "time_unit": "seconds",
                "interval_convention": "[start,end)",
                "portable": copy_media,
                **snapshot,
            },
        )
    return Path(destination).resolve()


def import_native(source: str | Path, destination: str | Path) -> AnnotationProject:
    from .project import AnnotationProject, validate_records

    root = Path(source).expanduser().resolve()
    payload = json.loads((root / "project.json").read_text())
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported annotation schema")
    records = payload["records"]
    for record in records:
        if record["type"] == "stream" and payload.get("portable"):
            record["path"] = str(safe_path(root, record["path"]))
    validate_records(records)
    with export_directory(destination) as stage:
        project = AnnotationProject.create(stage)
        project.edit(records)
    return AnnotationProject.open(destination)
