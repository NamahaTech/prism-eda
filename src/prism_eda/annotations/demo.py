"""Generate a small, clearly synthetic two-camera editor fixture on request."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from .exchange import export_directory, write_json
from .models import Annotation
from .project import AnnotationProject


def create_demo(destination: str | Path) -> AnnotationProject:
    """Write 6 seconds of generated imagery and mock controls, never real robot data."""
    destination = Path(destination).expanduser().resolve()
    with export_directory(destination) as stage:
        root = stage / "recording"
        frames = stage / "frames"
        frames.mkdir()
        features: dict[str, Any] = {
            "observation.state": {
                "dtype": "float32",
                "shape": [3],
                "names": ["x", "y", "gripper"],
            },
            "action": {
                "dtype": "float32",
                "shape": [3],
                "names": ["x", "y", "gripper"],
            },
        }
        for camera in ("front", "wrist"):
            key = f"observation.images.{camera}"
            features[key] = {
                "dtype": "video",
                "shape": [360, 640, 3],
                "names": ["height", "width", "channels"],
                "video_info": {
                    "video.fps": 10,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }
            for i in range(60):
                image = Image.new("RGB", (640, 360), "#c9c0af")
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 640, 58), fill="#26363d")
                draw.text(
                    (24, 20),
                    f"SYNTHETIC DEMO / {camera.upper()} / {i / 10:.1f}s",
                    fill="white",
                )
                draw.rounded_rectangle(
                    (420, 115, 595, 295),
                    radius=18,
                    fill="#788a91",
                    outline="#e3e8e7",
                    width=5,
                )
                shift = min(max(i - 15, 0), 30) / 30
                x, y = 180 + 300 * shift, 240 - 50 * np.sin(shift * np.pi)
                if camera == "wrist":
                    x = 640 - x
                draw.ellipse(
                    (x - 29, y - 18, x + 29, y + 18),
                    fill="#f4c668",
                    outline="#8d6431",
                    width=4,
                )
                draw.rectangle((x - 29, y - 5, x + 29, y + 38), fill="#d6a34f")
                draw.ellipse((x - 29, y + 20, x + 29, y + 47), fill="#d6a34f")
                draw.line((320, 65, x, y - 38), fill="#444d58", width=22)
                draw.line((x - 35, y - 35, x - 35, y + 15), fill="#27313a", width=9)
                draw.line((x + 35, y - 35, x + 35, y + 15), fill="#27313a", width=9)
                image.save(frames / f"{i:04d}.png")
            output = root / f"videos/chunk-000/{key}/episode_000000.mp4"
            output.parent.mkdir(parents=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-framerate",
                    "10",
                    "-i",
                    str(frames / "%04d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
        import shutil

        shutil.rmtree(frames)
        for name in (
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ):
            features[name] = {
                "dtype": "float32" if name == "timestamp" else "int64",
                "shape": [1],
                "names": None,
            }
        values = [
            [i / 60, float(np.sin(i / 60 * np.pi)), float(15 <= i < 45)]
            for i in range(60)
        ]
        table = pa.table(
            {
                "observation.state": pa.array(values, type=pa.list_(pa.float32())),
                "action": pa.array(
                    values[1:] + values[-1:], type=pa.list_(pa.float32())
                ),
                "timestamp": pa.array([i / 10 for i in range(60)], type=pa.float32()),
                "frame_index": list(range(60)),
                "episode_index": [0] * 60,
                "index": list(range(60)),
                "task_index": [0] * 60,
            }
        )
        data_path = root / "data/chunk-000/episode_000000.parquet"
        data_path.parent.mkdir(parents=True)
        pq.write_table(table, data_path)
        write_json(
            root / "meta/info.json",
            {
                "codebase_version": "v2.1",
                "robot_type": "synthetic_demo_not_for_training",
                "fps": 10,
                "features": features,
                "total_episodes": 1,
                "total_frames": 60,
                "total_tasks": 1,
                "chunks_size": 1000,
                "splits": {"train": "0:1"},
                "data_path": (
                    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
                ),
                "video_path": (
                    "videos/chunk-{episode_chunk:03d}/{video_key}/"
                    "episode_{episode_index:06d}.mp4"
                ),
            },
        )
        (root / "meta/episodes.jsonl").write_text(
            json.dumps(
                {
                    "episode_index": 0,
                    "length": 60,
                    "tasks": ["Move the cup into the tray"],
                }
            )
            + "\n"
        )
    project = AnnotationProject.create(destination / "project")
    eid = project.import_lerobot(destination / "recording")[0]
    parent = Annotation(eid, "task", 0, 6, label="Move cup to tray")
    project.put(parent)
    for start, end, label in (
        (0, 1.5, "Reach"),
        (1.5, 4.5, "Transport cup"),
        (4.5, 6, "Release"),
    ):
        project.put(
            Annotation(eid, "segment", start, end, label=label, parent_id=parent.id)
        )
    project.put(Annotation(eid, "event", 1.5, 1.5, label="Grasp begins"))
    cup = project.add_object(eid, "Cup", "cup")
    stream = next(
        s
        for s in project.records("stream", eid)
        if s["name"] == "observation.images.front"
    )
    project.put(
        Annotation(
            eid,
            "box",
            0,
            0,
            label="Cup",
            stream_id=stream["id"],
            object_id=cup.id,
            geometry={"x": 150, "y": 220, "width": 65, "height": 70},
        )
    )
    return project
