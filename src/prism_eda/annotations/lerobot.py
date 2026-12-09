"""Local LeRobot adapters. Recorded states/actions are never inferred from video."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .exchange import export_directory, safe_path, write_json
from .models import Episode, Stream

if TYPE_CHECKING:
    from .project import AnnotationProject


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def import_lerobot(
    project: AnnotationProject, source: str | Path, *, episodes: list[int] | None = None
) -> list[str]:
    """Import metadata and references only. No video decode or remote download."""
    initial_revision = project.revision
    root = Path(source).expanduser().resolve(strict=True)
    info = json.loads((root / "meta/info.json").read_text())
    version = info["codebase_version"]
    if version not in {"v2.0", "v2.1", "v3.0"}:
        raise ValueError(f"Unsupported LeRobot version: {version}")
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Dataset fps must be positive")
    if version == "v3.0":
        episode_rows = (
            ds.dataset(root / "meta/episodes", format="parquet").to_table().to_pylist()
        )
    else:
        episode_rows = _jsonl(root / "meta/episodes.jsonl")
    if episodes is not None:
        missing = set(episodes) - {e["episode_index"] for e in episode_rows}
        if missing:
            raise ValueError(f"Unknown source episodes: {sorted(missing)}")
        episode_rows = [e for e in episode_rows if e["episode_index"] in episodes]
    existing = {
        (e["metadata"].get("source_root"), e["metadata"].get("source_episode"))
        for e in project.records("episode")
    }
    modality_file = root / "meta/modality.json"
    source_modality = (
        json.loads(modality_file.read_text()) if modality_file.is_file() else None
    )
    records: list[dict[str, Any]] = []
    ids = []
    for row in episode_rows:
        index, length = int(row["episode_index"]), int(row["length"])
        if (str(root), index) in existing:
            raise ValueError(f"Episode {index} already imported")
        if length <= 0:
            raise ValueError("Empty robot episode")
        args = {
            "episode_index": index,
            "episode_chunk": index // info.get("chunks_size", 1000),
            "chunk_index": row.get("data/chunk_index", 0),
            "file_index": row.get("data/file_index", 0),
        }
        data_path = safe_path(root, info["data_path"].format(**args))
        if not data_path.is_file():
            raise FileNotFoundError(data_path)
        episode = Episode(
            name=f"Episode {index}",
            duration=length / fps,
            task=next(iter(row.get("tasks", [])), ""),
            split=next(
                (
                    name
                    for name, bounds in info.get("splits", {}).items()
                    if int(bounds.split(":")[0]) <= index < int(bounds.split(":")[1])
                ),
                "unassigned",
            ),
            metadata={
                "source_root": str(root),
                "source_episode": index,
                "source_info": info,
                "source_row": row,
                "source_modality": source_modality,
            },
        )
        records.append({"type": "episode", **asdict(episode)})
        ids.append(episode.id)
        telemetry = Stream(
            episode.id,
            "Robot telemetry",
            str(data_path),
            kind="telemetry",
            duration=episode.duration,
            metadata={
                "episode_index": index,
                "time_column": "timestamp",
                "features": info["features"],
            },
        )
        records.append({"type": "stream", **asdict(telemetry)})
        for name, feature in info["features"].items():
            if feature["dtype"] != "video":
                continue
            if version == "v3.0":
                args["chunk_index"] = row[f"videos/{name}/chunk_index"]
                args["file_index"] = row[f"videos/{name}/file_index"]
            path = safe_path(root, info["video_path"].format(video_key=name, **args))
            if not path.is_file():
                raise FileNotFoundError(path)
            start = float(row.get(f"videos/{name}/from_timestamp", 0))
            stream = Stream(
                episode.id,
                name,
                str(path),
                width=int(feature["shape"][1]),
                height=int(feature["shape"][0]),
                offset=-start,
                duration=start + episode.duration,
                metadata={
                    "episode_index": index,
                    "feature": feature,
                    "fps_hint": fps,
                    "orientation": "display",
                },
            )
            records.append({"type": "stream", **asdict(stream)})
    project.edit(records, expected_revision=initial_revision)
    return ids


def _episode_table(stream: dict[str, Any], max_rows: int) -> pa.Table:
    dataset = ds.dataset(stream["path"], format="parquet")
    predicate = ds.field("episode_index") == stream["metadata"]["episode_index"]
    batches, count = [], 0
    for batch in dataset.scanner(filter=predicate, batch_size=8192).to_batches():
        count += batch.num_rows
        if count > max_rows:
            raise ValueError(f"Episode exceeds the {max_rows} row export limit")
        batches.append(batch)
    if not batches:
        raise ValueError("No telemetry rows for episode")
    return pa.Table.from_batches(batches).sort_by("frame_index")


def _numeric_stats(table: pa.Table) -> dict[str, Any]:
    result = {}
    for name in table.column_names:
        try:
            array = np.asarray(table[name].to_pylist(), dtype=float)
        except (ValueError, TypeError):
            continue
        if array.ndim == 1:
            array = array[:, None]
        if array.size and np.isfinite(array).all():
            result[name] = {
                "min": array.min(axis=0).tolist(),
                "max": array.max(axis=0).tolist(),
                "mean": array.mean(axis=0).tolist(),
                "std": array.std(axis=0).tolist(),
                "count": [len(array)],
            }
    return result


def _aggregate(stats: list[dict[str, Any]]) -> dict[str, Any]:
    merged = {}
    for name in set.intersection(*(set(s) for s in stats)) if stats else set():
        values = [s[name] for s in stats]
        counts = np.array([s["count"][0] for s in values], dtype=float)
        weights = counts / counts.sum()
        means = np.array([s["mean"] for s in values])
        shape = (-1,) + (1,) * (means.ndim - 1)
        mean = (means * weights.reshape(shape)).sum(axis=0)
        variance = (
            (np.array([s["std"] for s in values]) ** 2 + (means - mean) ** 2)
            * weights.reshape(shape)
        ).sum(axis=0)
        merged[name] = {
            "min": np.min([s["min"] for s in values], axis=0).tolist(),
            "max": np.max([s["max"] for s in values], axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(variance).tolist(),
            "count": [int(counts.sum())],
        }
    return merged


def export_lerobot(
    project: AnnotationProject,
    destination: str | Path,
    *,
    episode_ids: list[str] | None = None,
    version: str = "v3.0",
    language: str = "episode",
    max_episode_rows: int = 250000,
    modality: dict[str, Any] | None = None,
    image_statistics: bool = True,
) -> Path:
    """Export whole recorded episodes, preserving control values and original video.

    ``language='deepest'`` maps the deepest certain task/segment to each step.
    All annotations remain in a sidecar. Equal-depth ambiguity aborts the export.
    GR00T exports use v2.1 with a caller-specified, semantically checked modality.
    """
    if version not in {"v2.1", "v3.0"} or language not in {"episode", "deepest"}:
        raise ValueError("Expected version v2.1/v3.0 and language episode/deepest")
    if modality is not None and version != "v2.1":
        raise ValueError("GR00T modality exports currently require v2.1")
    snapshot = project.snapshot()
    episodes = [r for r in snapshot["records"] if r["type"] == "episode"]
    if episode_ids is not None:
        if set(episode_ids) - {e["id"] for e in episodes}:
            raise ValueError("Unknown export episode")
        episodes = [e for e in episodes if e["id"] in episode_ids]
    if not episodes:
        raise ValueError("Select at least one episode")
    source_info = episodes[0]["metadata"].get("source_info")
    if source_info is None:
        raise ValueError("Training export requires imported recorded robot telemetry")
    info = json.loads(json.dumps(source_info))
    tasks: dict[str, int] = {}
    rows, episode_stats, total_frames = [], [], 0
    copied: dict[str, tuple[int, int]] = {}
    exported_ids = {e["id"] for e in episodes}
    with export_directory(destination) as stage:
        for index, episode in enumerate(episodes):
            current_info = episode["metadata"].get("source_info", {})
            if (
                current_info.get("features") != info["features"]
                or current_info.get("fps") != info["fps"]
                or current_info.get("robot_type") != info.get("robot_type")
            ):
                raise ValueError(
                    "Export episodes must share feature schema, fps and embodiment"
                )
            records = [
                r for r in snapshot["records"] if r.get("episode_id") == episode["id"]
            ]
            telemetry = [
                r for r in records if r["type"] == "stream" and r["kind"] == "telemetry"
            ]
            if len(telemetry) != 1:
                raise ValueError(
                    "Expected exactly one recorded telemetry stream per episode"
                )
            if telemetry[0]["offset"] or telemetry[0]["clock_scale"] != 1:
                raise ValueError(
                    "Export does not silently resample modified telemetry clocks"
                )
            table = _episode_table(telemetry[0], max_episode_rows)
            for required in ("observation.state", "action", "timestamp", "frame_index"):
                if required not in table.column_names:
                    raise ValueError(f"Missing recorded {required}")
            for required in ("observation.state", "action"):
                data = np.asarray(table[required].to_pylist(), dtype=float)
                if (
                    not np.isfinite(data).all()
                    or list(data.shape[1:]) != info["features"][required]["shape"]
                ):
                    raise ValueError(f"Invalid values or dimensions in {required}")
            times = np.asarray(table["timestamp"].to_pylist(), dtype=float)
            expected_times = np.arange(len(times)) / info["fps"]
            if not np.isfinite(times).all() or not np.allclose(
                times, expected_times, atol=1e-4, rtol=0
            ):
                raise ValueError(
                    "Training export requires an intact regular recorded time grid"
                )
            if not np.array_equal(
                table["frame_index"].to_pylist(), np.arange(len(times))
            ):
                raise ValueError("Recorded frame indices must be contiguous from zero")
            if abs(episode["duration"] - len(times) / info["fps"]) > 1e-4:
                raise ValueError(
                    "Episode duration changed; explicit sub-episode export is required"
                )
            activities = {
                r["id"]: r
                for r in records
                if r["type"] == "annotation" and r["kind"] in {"task", "segment"}
            }
            step_tasks = []
            for t in times:
                text = episode["task"]
                if language == "deepest":
                    candidates = []
                    for activity in activities.values():
                        if (
                            activity["start"] <= t < activity["end"]
                            and activity["status"] == "annotated"
                        ):
                            depth, parent = 0, activity["parent_id"]
                            while parent:
                                depth += 1
                                parent = activities[parent]["parent_id"]
                            candidates.append(
                                (depth, activity["text"] or activity["label"])
                            )
                    if candidates:
                        depth = max(d for d, _ in candidates)
                        texts = {s for d, s in candidates if d == depth}
                        if len(texts) != 1:
                            raise ValueError(
                                "Ambiguous overlapping activities for language export"
                            )
                        text = texts.pop()
                if not text.strip():
                    raise ValueError(
                        "Every training step needs an explicit task instruction"
                    )
                tasks.setdefault(text, len(tasks))
                step_tasks.append(tasks[text])
            replacements = {
                "episode_index": [index] * len(times),
                "index": list(range(total_frames, total_frames + len(times))),
                "task_index": step_tasks,
            }
            for key, values in replacements.items():
                column = pa.array(values, type=pa.int64())
                if key in table.column_names:
                    table = table.set_column(table.column_names.index(key), key, column)
                else:
                    table = table.append_column(key, column)
            chunk, file_index = index // 1000, index % 1000
            data_relative = (
                f"data/chunk-{chunk:03d}/file-{file_index:03d}.parquet"
                if version == "v3.0"
                else f"data/chunk-{chunk:03d}/episode_{index:06d}.parquet"
            )
            target = stage / data_relative
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, target)
            row = {
                "episode_index": index,
                "length": len(times),
                "tasks": [s for s, i in tasks.items() if i in set(step_tasks)],
                "dataset_from_index": total_frames,
                "dataset_to_index": total_frames + len(times),
                "data/chunk_index": chunk,
                "data/file_index": file_index,
            }
            for stream in [
                r for r in records if r["type"] == "stream" and r["kind"] == "video"
            ]:
                key = stream["name"]
                if (
                    key not in info["features"]
                    or info["features"][key]["dtype"] != "video"
                ):
                    raise ValueError("Unmapped video stream in training export")
                if stream["clock_scale"] != 1:
                    raise ValueError(
                        "Training export cannot silently change camera clocks"
                    )
                source = Path(stream["path"])
                start = -stream["offset"]
                if version == "v2.1" and start != 0:
                    raise ValueError(
                        "v2.1 needs per-episode videos; use v3.0 for shared shards"
                    )
                if version == "v3.0":
                    # Preserve bytes and offsets, including shared source shards.
                    cache_key = f"{key}:{source}"
                    if cache_key not in copied:
                        n = len(copied)
                        copied[cache_key] = (n // 1000, n % 1000)
                        vc, vf = copied[cache_key]
                        relative = f"videos/{key}/chunk-{vc:03d}/file-{vf:03d}.mp4"
                        target = safe_path(stage, relative)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, target)
                    vc, vf = copied[cache_key]
                    row.update(
                        {
                            f"videos/{key}/chunk_index": vc,
                            f"videos/{key}/file_index": vf,
                            f"videos/{key}/from_timestamp": start,
                            f"videos/{key}/to_timestamp": start + episode["duration"],
                        }
                    )
                else:
                    target = safe_path(
                        stage, f"videos/chunk-{chunk:03d}/{key}/episode_{index:06d}.mp4"
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
            expected_cameras = {
                k for k, f in info["features"].items() if f["dtype"] == "video"
            }
            actual_cameras = {
                r["name"]
                for r in records
                if r["type"] == "stream" and r["kind"] == "video"
            }
            if not expected_cameras or expected_cameras != actual_cameras:
                raise ValueError("Missing or duplicate camera mapping")
            stats = _numeric_stats(table)
            if image_statistics:
                from .video_stats import rgb_statistics

                for stream in [
                    r for r in records if r["type"] == "stream" and r["kind"] == "video"
                ]:
                    stats[stream["name"]] = rgb_statistics(stream, episode["duration"])
            episode_stats.append(stats)
            if version == "v3.0":
                row.update(
                    {
                        f"stats/{name}/{stat}": value
                        for name, values in stats.items()
                        for stat, value in values.items()
                    }
                )
                row["meta/episodes/chunk_index"] = 0
                row["meta/episodes/file_index"] = 0
            rows.append(row)
            total_frames += len(times)
        info.update(
            codebase_version=version,
            total_episodes=len(rows),
            total_frames=total_frames,
            total_tasks=len(tasks),
            total_chunks=(len(rows) + 999) // 1000,
            chunks_size=1000,
            total_videos=len(rows) * len(expected_cameras),
            splits={"train": f"0:{len(rows)}"},
        )
        # Preserve split assignments rather than placing evaluation data in train.
        split_indices: dict[str, list[int]] = {}
        for i, e in enumerate(episodes):
            split_indices.setdefault(e["split"], []).append(i)
        info["splits"] = {}
        for split, indices in split_indices.items():
            if indices != list(range(indices[0], indices[-1] + 1)):
                raise ValueError(
                    "Export each split separately or group episodes contiguously"
                )
            info["splits"][split] = f"{indices[0]}:{indices[-1] + 1}"
        if version == "v3.0":
            info["data_path"] = (
                "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
            )
            info["video_path"] = (
                "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
            )
            target = stage / "meta/episodes/chunk-000/file-000.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), target)
            import pandas as pd

            pd.DataFrame(
                {"task_index": list(tasks.values())}, index=list(tasks)
            ).to_parquet(stage / "meta/tasks.parquet")
        else:
            info["data_path"] = (
                "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
            )
            info["video_path"] = (
                "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            )
            _write_jsonl(stage / "meta/episodes.jsonl", rows)
            _write_jsonl(
                stage / "meta/tasks.jsonl",
                [{"task": s, "task_index": i} for s, i in tasks.items()],
            )
            _write_jsonl(
                stage / "meta/episodes_stats.jsonl",
                [{"episode_index": i, "stats": s} for i, s in enumerate(episode_stats)],
            )
        write_json(stage / "meta/info.json", info)
        write_json(stage / "meta/stats.json", _aggregate(episode_stats))
        if modality is not None:
            if not all(key in modality for key in ("state", "action", "video")):
                raise ValueError(
                    "GR00T modality needs state, action, and video mappings"
                )
            for group, feature in (
                ("state", "observation.state"),
                ("action", "action"),
            ):
                width = info["features"][feature]["shape"][0]
                covered: set[int] = set()
                for component in modality[group].values():
                    start, end = component.get("start"), component.get("end")
                    if (
                        type(start) is not int
                        or type(end) is not int
                        or not 0 <= start < end <= width
                    ):
                        raise ValueError(f"Invalid GR00T {group} dimension slice")
                    dimension_indices = set(range(start, end))
                    if covered & dimension_indices:
                        raise ValueError(f"Overlapping GR00T {group} slices")
                    covered |= dimension_indices
                if covered != set(range(width)):
                    raise ValueError(
                        f"GR00T {group} mapping must cover every dimension"
                    )
            if {
                v.get("original_key") for v in modality["video"].values()
            } != expected_cameras:
                raise ValueError("GR00T video mapping must match exported cameras")
            for mapping in modality.get("annotation", {}).values():
                if mapping.get("original_key") != "task_index":
                    raise ValueError(
                        "This export maps GR00T language through task_index"
                    )
            write_json(stage / "meta/modality.json", modality)
        write_json(
            stage / "annotations.json",
            {
                "schema_version": 1,
                "episode_mapping": {e["id"]: i for i, e in enumerate(episodes)},
                "records": [
                    r
                    for r in snapshot["records"]
                    if r.get("episode_id", r["id"]) in exported_ids
                ],
            },
        )
        write_json(
            stage / "export-report.json",
            {
                "project_revision": snapshot["revision"],
                "format": version,
                "language_mapping": language,
                "action_values": "preserved",
                "image_statistics": (
                    {
                        "basis": "estimate",
                        "frames_per_episode": 8,
                        "resize": [32, 32],
                        "selection": "uniform presentation times",
                    }
                    if image_statistics
                    else {"basis": "not_computed"}
                ),
                "sidecar_only": "Geometry, Q&A, events, hierarchy, and provenance",
                "limitations": [
                    "RGB normalization uses sampled, downscaled frames when enabled.",
                    "Check training compatibility against a pinned framework version.",
                    "Shared video shards may include unselected episode footage.",
                ],
            },
        )
    return Path(destination).resolve()
