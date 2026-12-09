"""CVAT tracks mapped to actual presentation timestamps, never nominal FPS."""

from __future__ import annotations

import bisect
import json
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exchange import export_directory, write_json
from ..media import inspect_media
from ..models import Episode, Object, Stream
from .common import annotation, commit
from .cvat_shapes import (
    flag,
    read_shape,
    read_xml,
    schemas_from_xml,
    write_labels,
    write_shape,
)

if TYPE_CHECKING:
    from ..project import AnnotationProject

MAX_VIDEO_FRAMES = 250_000


def frame_times(path: str | Path) -> list[float]:
    """Bound decoding to 250k frames and 120 seconds of wall time."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-select_streams",
                "v:0",
                "-read_intervals",
                f"%+#{MAX_VIDEO_FRAMES + 1}",
                "-show_entries",
                "frame=best_effort_timestamp_time:packet=pts_time",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            check=True,
            timeout=120,
        )
    except (subprocess.SubprocessError, FileNotFoundError) as exc:
        raise ValueError(
            "Frame indexing requires FFprobe and a decodable local video (120s limit)"
        ) from exc
    entries = json.loads(result.stdout).get("packets_and_frames", [])
    if sum(r["type"] == "packet" for r in entries) > MAX_VIDEO_FRAMES:
        raise ValueError("Video exceeds the 250,000-packet indexing limit")
    rows = [r for r in entries if r["type"] == "frame"]
    if not rows or len(rows) > MAX_VIDEO_FRAMES:
        raise ValueError("Video must contain between 1 and 250,000 frames")
    times = [float(r["best_effort_timestamp_time"]) for r in rows]
    if any(not math.isfinite(t) for t in times) or any(
        a >= b for a, b in zip(times, times[1:])
    ):
        raise ValueError(
            "Video needs finite, strictly increasing presentation timestamps"
        )
    return [t - times[0] for t in times]


def import_cvat_video(
    project: AnnotationProject,
    source: str | Path,
    *,
    video_path: str | Path,
    split: str = "unassigned",
    offset: float = 0,
    clock_scale: float = 1,
) -> list[str]:
    revision = project.revision
    tree = read_xml(Path(source).expanduser().resolve())
    if any(c.tag not in {"version", "meta", "track"} for c in tree):
        raise ValueError("Expected a CVAT video-track document")
    path = Path(video_path).expanduser().resolve(strict=True)
    info = inspect_media(path)
    if info["kind"] != "video":
        raise ValueError("CVAT tracks require a video")
    if (
        not math.isfinite(offset)
        or offset < 0
        or not math.isfinite(clock_scale)
        or clock_scale <= 0
    ):
        raise ValueError(
            "Video import needs nonnegative offset and positive clock scale"
        )
    times = frame_times(path)
    original = tree.find("meta/task/original_size")
    if original is not None and (
        int(original.findtext("width", "0")),
        int(original.findtext("height", "0")),
    ) != (info["width"], info["height"]):
        raise ValueError("CVAT dimensions do not match the video")
    if tree.findtext("meta/task/frame_filter", ""):
        raise ValueError(
            "Filtered CVAT tasks require explicit frame remapping before import"
        )
    if int(tree.findtext("meta/task/start_frame", "0")) != 0:
        raise ValueError(
            "Trimmed CVAT tasks require explicit frame remapping before import"
        )
    stop = tree.findtext("meta/task/stop_frame")
    if stop is not None and int(stop) >= len(times):
        raise ValueError("CVAT frame range exceeds the supplied video")
    episode = Episode(path.stem, offset + info["duration"] * clock_scale, split=split)
    stream = Stream(
        episode.id, path.stem, str(path), offset=offset, clock_scale=clock_scale, **info
    )
    sr = {"type": "stream", **asdict(stream)}
    records = [{"type": "episode", **asdict(episode)}, sr]
    schemas, ids = schemas_from_xml(tree), set()
    for track in tree.findall("track"):
        tid, label = track.attrib["id"], track.attrib["label"]
        if tid in ids:
            raise ValueError("Duplicate CVAT track ID")
        ids.add(tid)
        obj = Object(episode.id, f"{label} / {tid}", category=label)
        records.append({"type": "object", **asdict(obj)})
        seen, kinds = set(), set()
        for shape in track:
            frame = int(shape.attrib["frame"])
            if frame in seen or not 0 <= frame < len(times):
                raise ValueError("Duplicate or out-of-range CVAT track frame")
            seen.add(frame)
            kind, geometry, attrs = read_shape(
                shape, label, stream.width, stream.height, schemas
            )
            if kind == "classification":
                raise ValueError("CVAT video tracks cannot contain image tags")
            kinds.add(kind)
            attrs["cvat_keyframe"] = flag(shape, "keyframe", "1")
            record = annotation(sr, kind, label, geometry, attrs)
            record.update(
                {
                    "object_id": obj.id,
                    "start": offset + times[frame] * clock_scale,
                    "end": offset + times[frame] * clock_scale,
                    "origin": "imported" if attrs["cvat_keyframe"] else "interpolated",
                }
            )
            records.append(record)
        if len(kinds) != 1:
            raise ValueError("CVAT track must contain one nonempty geometry kind")
    return commit(project, records, revision)


def export_cvat_video(
    project: AnnotationProject,
    destination: str | Path,
    *,
    stream_id: str,
    allow_lossy: bool = False,
    copy_media: bool = False,
) -> Path:
    snapshot = project.snapshot()
    stream = next(
        (
            r
            for r in snapshot["records"]
            if r["id"] == stream_id and r["type"] == "stream"
        ),
        None,
    )
    if stream is None or stream["kind"] != "video":
        raise ValueError("Choose one video stream for each CVAT track export")
    records = [
        r
        for r in snapshot["records"]
        if (r["id"] if r["type"] == "episode" else r["episode_id"])
        == stream["episode_id"]
    ]
    snapshot["records"] = records
    actual = inspect_media(Path(stream["path"]))
    if actual["kind"] != "video" or any(
        actual[key] != stream[key] for key in ("width", "height", "duration")
    ):
        raise ValueError("Video media no longer matches the registered stream")
    times = frame_times(stream["path"])
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    losses = [
        {"id": r["id"], "reason": "other camera or telemetry retained only in sidecar"}
        for r in records
        if r["type"] == "stream" and r["id"] != stream_id
    ]
    preserved = {
        "outside",
        "cvat_keyframe",
        "cvat_flags",
        "cvat_attributes",
        "cvat_point_keyframes",
        "cvat_point_attributes",
    }
    for a in (r for r in records if r["type"] == "annotation"):
        if (
            a["stream_id"] != stream_id
            or a["kind"] not in {"box", "rotated_box", "polygon", "mask", "keypoints"}
            or not a["object_id"]
            or a["status"] != "annotated"
        ):
            losses.append(
                {
                    "id": a["id"],
                    "reason": "not a certain spatial track on the selected camera",
                }
            )
            continue
        if a["parent_id"] or a["text"] or set(a["attributes"]) - preserved:
            losses.append(
                {
                    "id": a["id"],
                    "reason": "extra semantics retained only in native sidecar",
                }
            )
        if a["kind"] == "keypoints" and any(
            k in a["geometry"] for k in ("bbox", "instance_geometry", "flip_idx")
        ):
            losses.append(
                {
                    "id": a["id"],
                    "reason": "pose instance region retained only in native sidecar",
                }
            )
        t = (a["start"] - stream["offset"]) / stream["clock_scale"]
        i = bisect.bisect_left(times, t)
        candidates = [j for j in (i - 1, i) if 0 <= j < len(times)]
        index = min(candidates, key=lambda j: abs(times[j] - t))
        if abs(times[index] - t) > 1e-6:
            raise ValueError(
                "Annotation does not land on an actual video frame; no implicit "
                "rounding"
            )
        groups[a["object_id"]].append((index, a))
    episode = next(r for r in records if r["type"] == "episode")
    if episode["task"] or episode["metadata"] or episode["outcome"] != "unknown":
        losses.append(
            {
                "id": episode["id"],
                "reason": "episode semantics retained only in native sidecar",
            }
        )
    if losses and not allow_lossy:
        raise ValueError(
            "CVAT video conversion would lose semantics; inspect with "
            "allow_lossy=True and the native sidecar"
        )
    if not groups:
        raise ValueError("No exportable persistent object tracks on this camera")
    tree = ET.Element("annotations")
    ET.SubElement(tree, "version").text = "1.1"
    task = ET.SubElement(ET.SubElement(tree, "meta"), "task")
    for k, v in {
        "mode": "interpolation",
        "size": str(len(times)),
        "start_frame": "0",
        "stop_frame": str(len(times) - 1),
        "frame_filter": "",
        "flipped": "False",
    }.items():
        ET.SubElement(task, k).text = v
    size = ET.SubElement(task, "original_size")
    for key in ("width", "height"):
        ET.SubElement(size, key).text = str(stream[key])
    write_labels(task, [a for group in groups.values() for _, a in group])
    mapping = {}
    for i, (identity, entries) in enumerate(sorted(groups.items())):
        if (
            len({a["kind"] for _, a in entries}) != 1
            or len({a["label"] for _, a in entries}) != 1
            or len({f for f, _ in entries}) != len(entries)
        ):
            raise ValueError(
                "A CVAT track needs one label/kind and one shape per frame"
            )
        mapping[str(i)] = identity
        track = ET.SubElement(
            tree,
            "track",
            {"id": str(i), "label": entries[0][1]["label"], "source": "manual"},
        )
        for frame, a in sorted(entries, key=lambda item: item[0]):
            write_shape(track, a, frame=frame)
    with export_directory(destination) as stage:
        if copy_media:
            for r in records:
                if r["type"] == "stream":
                    path = Path(r["path"])
                    relative = f"media/{r['id']}{path.suffix}"
                    (stage / "media").mkdir(exist_ok=True)
                    shutil.copyfile(path, stage / relative)
                    r["path"] = relative
        ET.indent(tree)
        ET.ElementTree(tree).write(
            stage / "annotations.xml", encoding="utf-8", xml_declaration=True
        )
        write_json(
            stage / "project.json",
            {"schema_version": 1, "portable": copy_media, **snapshot},
        )
        write_json(
            stage / "frame-times.json",
            {
                "stream_id": stream_id,
                "source_times": times,
                "offset": stream["offset"],
                "clock_scale": stream["clock_scale"],
            },
        )
        write_json(
            stage / "conversion-report.json",
            {
                "format": "CVAT for video 1.1",
                "revision": snapshot["revision"],
                "losses": losses,
                "track_objects": mapping,
                "interpolation": (
                    "Recorded shapes and visibility/keyframe flags are preserved. CVAT "
                    "may interpolate or extend tracks between/after samples; no "
                    "synthetic frames are created here."
                ),
                "media": "Copied all episode streams"
                if copy_media
                else "Original media referenced in place",
            },
        )
    return Path(destination).resolve()
