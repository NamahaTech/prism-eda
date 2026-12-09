"""Explicit sub-episode derivation. Originals and control values remain untouched."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .exchange import export_directory
from .lerobot import _episode_table

if TYPE_CHECKING:
    from .project import AnnotationProject


def derive_subepisode(
    project: AnnotationProject,
    episode_id: str,
    destination: str | Path,
    *,
    start: float,
    end: float,
) -> AnnotationProject:
    """Create a separate project for [start,end), aligned to the control grid.

    Videos are re-encoded to H.264; annotation times are rebased and overlapping
    spans clipped. Original terminal flags/actions are retained, never fabricated.
    Parent recording provenance is retained. Requires FFmpeg, no GPU.
    """
    from .project import AnnotationProject, validate_records

    snapshot = project.snapshot(episode_id)
    records = snapshot["records"]
    episode = next(r for r in records if r["type"] == "episode")
    if (
        not np.isfinite([start, end]).all()
        or not 0 <= start < end <= episode["duration"]
    ):
        raise ValueError("Sub-episode must fit inside the recording")
    info = episode["metadata"].get("source_info")
    if not info:
        raise ValueError("Sub-episode export requires synchronized robot telemetry")
    fps = info["fps"]
    indices = [round(start * fps), round(end * fps)]
    if not np.allclose([start * fps, end * fps], indices, atol=1e-5, rtol=0):
        raise ValueError("Sub-episode boundaries must align with the control grid")
    duration = end - start
    selected = []
    for r in records:
        if r["type"] == "annotation":
            point = r["start"] == r["end"]
            if (point and not start <= r["start"] < end) or (
                not point and (r["end"] <= start or r["start"] >= end)
            ):
                continue
            r["start"], r["end"] = (
                max(r["start"], start) - start,
                min(r["end"], end) - start,
            )
        selected.append(r)
    episode["duration"] = duration
    episode["name"] += f" [{start:g}–{end:g}s]"
    episode["metadata"]["derived_from"] = {
        "episode_id": episode_id,
        "start": start,
        "end": end,
        "project_revision": snapshot["revision"],
        "boundary": "truncated; original terminal flags retained",
    }
    destination = Path(destination).expanduser().resolve()
    with export_directory(destination) as stage:
        for r in selected:
            if r["type"] != "stream":
                continue
            if r["kind"] == "telemetry":
                if r["clock_scale"] != 1 or r["offset"]:
                    raise ValueError("Cannot silently resample telemetry clocks")
                table = _episode_table(r, 250000)
                if indices[1] > len(table):
                    raise ValueError("Telemetry does not cover the requested interval")
                times = np.asarray(table["timestamp"].to_pylist())
                if not np.allclose(
                    times, np.arange(len(times)) / fps, atol=1e-4, rtol=0
                ):
                    raise ValueError("Telemetry is not on the declared control grid")
                table = table.slice(indices[0], indices[1] - indices[0])
                for name, values in {
                    "timestamp": np.arange(len(table)) / fps,
                    "frame_index": np.arange(len(table)),
                    "index": np.arange(len(table)),
                }.items():
                    field = (
                        table.schema.field(name)
                        if name in table.column_names
                        else pa.field(name, pa.int64())
                    )
                    column = pa.array(values, type=field.type)
                    if name in table.column_names:
                        table = table.set_column(
                            table.column_names.index(name), field, column
                        )
                    else:
                        table = table.append_column(field, column)
                relative = f"media/{r['id']}.parquet"
                (stage / "media").mkdir(exist_ok=True)
                pq.write_table(table, stage / relative)
            elif r["kind"] == "video":
                if r["clock_scale"] != 1:
                    raise ValueError(
                        "Clock drift correction needs an explicit resampling policy"
                    )
                source_start = start - r["offset"]
                if source_start < 0 or source_start + duration > r["duration"] + 1e-4:
                    raise ValueError("Camera does not cover the requested interval")
                relative = f"media/{r['id']}.mp4"
                (stage / "media").mkdir(exist_ok=True)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-protocol_whitelist",
                        "file,pipe",
                        "-ss",
                        str(source_start),
                        "-i",
                        r["path"],
                        "-t",
                        str(duration),
                        "-an",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(stage / relative),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=600,
                )
                r["metadata"]["derivation"] = (
                    "H.264 re-encode of explicit temporal crop"
                )
                feature = info["features"][r["name"]]
                feature.setdefault("video_info", {}).update(
                    {"video.codec": "h264", "video.pix_fmt": "yuv420p"}
                )
            else:
                continue
            r["path"] = str(destination / relative)
            r["duration"], r["offset"] = duration, 0
        validate_records(selected)
        output = AnnotationProject.create(stage)
        output.edit(selected)
    return AnnotationProject.open(destination)
