"""Attach user-recorded controls to media without changing the recordings."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from .models import Stream, record_dict

if TYPE_CHECKING:
    from .project import AnnotationProject


def attach_telemetry(
    project: AnnotationProject,
    episode_id: str,
    path: str | Path,
    *,
    fps: float,
    robot_type: str,
    state_names: list[str],
    action_names: list[str],
    units: dict[str, str],
    action_representation: str,
    coordinate_frame: str,
    source_episode_index: int = 0,
) -> Stream:
    """Attach a LeRobot-shaped Parquet recording with explicit control semantics.

    Required columns: timestamp, frame_index, episode_index, observation.state,
    action. State/action columns are fixed-width lists; no values are synthesized.
    """
    from .models import finite

    if finite(fps, "fps", 0) == 0 or not robot_type or not coordinate_frame:
        raise ValueError("Declare positive fps, robot type, and coordinate frame")
    if action_representation not in {"absolute", "relative", "velocity", "torque"}:
        raise ValueError("Declare absolute, relative, velocity, or torque actions")
    if (
        not state_names
        or not action_names
        or any(
            name not in units or not units[name] for name in state_names + action_names
        )
    ):
        raise ValueError("Every state/action dimension needs a name and unit")
    path = Path(path).expanduser().resolve(strict=True)
    schema = pq.read_schema(path)
    required = {
        "timestamp",
        "frame_index",
        "episode_index",
        "observation.state",
        "action",
    }
    if not required <= set(schema.names):
        raise ValueError(
            f"Missing telemetry columns: {sorted(required - set(schema.names))}"
        )
    snapshot = project.snapshot(episode_id)
    episode = next(r for r in snapshot["records"] if r["type"] == "episode")
    if any(
        r["type"] == "stream" and r["kind"] == "telemetry" for r in snapshot["records"]
    ):
        raise ValueError("Episode already has robot telemetry")
    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [len(state_names)],
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": [len(action_names)],
            "names": action_names,
        },
    }
    for name in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        features[name] = {
            "dtype": "float32" if name == "timestamp" else "int64",
            "shape": [1],
            "names": None,
        }
    for camera in [
        r for r in snapshot["records"] if r["type"] == "stream" and r["kind"] == "video"
    ]:
        features[camera["name"]] = {
            "dtype": "video",
            "shape": [camera["height"], camera["width"], 3],
            "names": ["height", "width", "channels"],
        }
    episode["metadata"]["source_info"] = {
        "codebase_version": "v2.1",
        "fps": fps,
        "robot_type": robot_type,
        "features": features,
    }
    semantics = {
        "units": units,
        "action_representation": action_representation,
        "coordinate_frame": coordinate_frame,
    }
    episode["metadata"]["control_semantics"] = semantics
    stream = Stream(
        episode_id,
        "Robot telemetry",
        str(path),
        kind="telemetry",
        duration=episode["duration"],
        metadata={
            "time_column": "timestamp",
            "episode_index": source_episode_index,
            "features": features,
            **semantics,
        },
    )
    project.edit(
        [episode, {"type": "stream", **record_dict(stream)}],
        expected_revision=snapshot["revision"],
    )
    return stream
