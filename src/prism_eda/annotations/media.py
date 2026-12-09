"""Bounded local media inspection. Video tools are never imported by core EDA."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError


def inspect_media(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as im:
            if getattr(im, "n_frames", 1) > 1:
                raise ValueError("Animated images need explicit conversion to video")
            oriented = ImageOps.exif_transpose(im)
            return {
                "kind": "image",
                "width": oriented.width,
                "height": oriented.height,
                "duration": 0.0,
                "metadata": {"orientation": "display"},
            }
    except UnidentifiedImageError:
        pass
    try:
        output = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,time_base,duration,start_time:"
                "stream_side_data=rotation:format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Video inspection needs FFmpeg (ffprobe) on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("Cannot decode this local video") from exc
    info = json.loads(output.stdout)
    if not info.get("streams"):
        raise ValueError("No video stream found")
    stream = info["streams"][0]
    rotation = next(
        (s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0
    )
    width, height = stream["width"], stream["height"]
    if abs(rotation) % 180 == 90:
        width, height = height, width
    rate = stream.get("avg_frame_rate", "0/1")
    return {
        "kind": "video",
        "width": width,
        "height": height,
        "duration": float(stream.get("duration") or info["format"]["duration"]),
        "metadata": {
            "orientation": "display",
            "rotation": rotation,
            "fps_hint": float(Fraction(rate)) if rate != "0/0" else 0,
            "time_base": stream.get("time_base"),
            "start_time": stream.get("start_time", "0"),
        },
    }


def telemetry_window(
    stream: dict[str, Any], start: float, end: float, limit: int = 500
) -> dict[str, Any]:
    """Read only a bounded time range; disclose thinning for browser plots."""
    import pyarrow.dataset as ds

    if not 0 <= start <= end or end - start > 120:
        raise ValueError("Telemetry windows must be <=120 seconds")
    time_column = stream["metadata"].get("time_column", "timestamp")
    dataset = ds.dataset(stream["path"], format="parquet")
    lower = (start - stream["offset"]) / stream["clock_scale"]
    upper = (end - stream["offset"]) / stream["clock_scale"]
    predicate = (ds.field(time_column) >= lower) & (ds.field(time_column) <= upper)
    episode_index = stream["metadata"].get("episode_index")
    if episode_index is not None:
        predicate = predicate & (ds.field("episode_index") == episode_index)
    rows: list[dict[str, Any]] = []
    truncated = False
    for batch in dataset.scanner(filter=predicate, batch_size=2048).to_batches():
        rows.extend(batch.to_pylist())
        if len(rows) >= 10000:
            rows = rows[:10000]
            truncated = True
            break
    stride = max(1, (len(rows) + limit - 1) // limit)
    return {
        "rows": rows[::stride],
        "stride": stride,
        "truncated": truncated,
        "time_column": time_column,
    }
