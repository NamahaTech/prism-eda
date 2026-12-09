import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prism_eda.annotations import Annotation, AnnotationProject


@pytest.fixture
def robot_data(tmp_path):
    root = tmp_path / "recorded"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "videos/chunk-000/observation.images.front").mkdir(parents=True)
    features = {
        "observation.state": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
        "action": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
        "observation.images.front": {"dtype": "video", "shape": [80, 100, 3]},
    }
    for k in ("timestamp", "index", "frame_index", "episode_index", "task_index"):
        features[k] = {
            "dtype": "float32" if k == "timestamp" else "int64",
            "shape": [1],
        }
    info = {
        "codebase_version": "v2.1",
        "fps": 10,
        "robot_type": "synthetic_test",
        "features": features,
        "splits": {"train": "0:2"},
        "data_path": (
            "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        ),
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/"
            "episode_{episode_index:06d}.mp4"
        ),
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    rows = []
    for episode in range(2):
        table = pa.table(
            {
                "observation.state": [[float(i), 2.0] for i in range(10)],
                "action": [[float(i + 1), 3.0] for i in range(10)],
                "timestamp": [i / 10 for i in range(10)],
                "frame_index": list(range(10)),
                "index": list(range(episode * 10, episode * 10 + 10)),
                "episode_index": [episode] * 10,
                "task_index": [0] * 10,
            }
        )
        pq.write_table(table, root / f"data/chunk-000/episode_{episode:06d}.parquet")
        (
            root
            / f"videos/chunk-000/observation.images.front/episode_{episode:06d}.mp4"
        ).write_bytes(b"opaque-video-fixture")
        rows.append({"episode_index": episode, "length": 10, "tasks": ["Move cup"]})
    (root / "meta/episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return root


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_export_preserves_controls_and_maps_nested_language(
    robot_data, tmp_path, version
):
    before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in robot_data.rglob("*")
        if p.is_file()
    }
    project = AnnotationProject.create(tmp_path / "project")
    ids = project.import_lerobot(robot_data, episodes=[0])
    task = Annotation(ids[0], "task", 0, 1, label="Move")
    project.put(task)
    project.put(
        Annotation(ids[0], "segment", 0.2, 0.5, label="Grasp", parent_id=task.id)
    )
    target = project.export_lerobot(
        tmp_path / "out", version=version, language="deepest", image_statistics=False
    )
    table = pq.read_table(next((target / "data").rglob("*.parquet")))
    np.testing.assert_array_equal(
        table["action"].to_pylist(), [[i + 1, 3] for i in range(10)]
    )
    assert table["task_index"].to_pylist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    other = AnnotationProject.create(tmp_path / "other")
    assert len(other.import_lerobot(target)) == 1
    assert (target / "annotations.json").is_file()
    assert before == {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in robot_data.rglob("*")
        if p.is_file()
    }


def test_ambiguous_language_aborts_atomically(robot_data, tmp_path):
    project = AnnotationProject.create(tmp_path / "project")
    eid = project.import_lerobot(robot_data, episodes=[0])[0]
    project.put(Annotation(eid, "segment", 0, 1, label="Reach"))
    project.put(Annotation(eid, "segment", 0, 1, label="Lift"))
    with pytest.raises(ValueError, match="Ambiguous"):
        project.export_lerobot(tmp_path / "bad", language="deepest")
    assert not (tmp_path / "bad").exists()


def test_video_only_is_not_a_robot_training_dataset(tmp_path):
    project = AnnotationProject.create(tmp_path / "project")
    project.add_episode("Human video", 5)
    with pytest.raises(ValueError, match="recorded robot telemetry"):
        project.export_lerobot(tmp_path / "bad")


def test_corrupt_time_grid_rejected(robot_data, tmp_path):
    path = robot_data / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(path)
    table = table.set_column(
        table.column_names.index("timestamp"), "timestamp", pa.array([0.0] * 10)
    )
    pq.write_table(table, path)
    project = AnnotationProject.create(tmp_path / "project")
    project.import_lerobot(robot_data, episodes=[0])
    with pytest.raises(ValueError, match="regular recorded time grid"):
        project.export_lerobot(tmp_path / "bad")
