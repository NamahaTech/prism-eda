"""Real encoded media tests, skipped only when the optional FFmpeg tools are absent."""

import json
import shutil
from dataclasses import asdict

import numpy as np
import pyarrow.parquet as pq
import pytest

from prism_eda.annotations import Annotation, box_at, derive_subepisode
from prism_eda.annotations.demo import create_demo


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for encoded-media integration tests")
    return create_demo(tmp_path_factory.mktemp("video") / "demo")


def test_subepisode_rebases_without_changing_controls(demo, tmp_path):
    episode = demo.records("episode")[0]
    before = demo.snapshot()
    sub = derive_subepisode(demo, episode["id"], tmp_path / "clip", start=1.5, end=4.5)
    assert demo.snapshot() == before
    assert sub.records("episode")[0]["duration"] == 3
    streams = sub.records("stream")
    telemetry = next(s for s in streams if s["kind"] == "telemetry")
    table = pq.read_table(telemetry["path"])
    original = pq.read_table(
        next(s for s in demo.records("stream") if s["kind"] == "telemetry")["path"]
    )
    np.testing.assert_array_equal(
        table["action"].to_pylist(), original.slice(15, 30)["action"].to_pylist()
    )
    assert table["frame_index"].to_pylist() == list(range(30))
    assert [
        a["label"] for a in sub.records("annotation") if a["kind"] == "segment"
    ] == ["Transport cup"]
    output = sub.export_lerobot(tmp_path / "training", language="deepest")
    stats = json.loads((output / "meta/stats.json").read_text())
    assert np.array(stats["observation.images.front"]["mean"]).shape == (3, 1, 1)
    assert stats["observation.images.front"]["count"] == [8]
    with pytest.raises(ValueError, match="control grid"):
        derive_subepisode(demo, episode["id"], tmp_path / "bad", start=0.15, end=1)
    assert not (tmp_path / "bad").exists()


def test_interpolation_is_explicit_and_respects_visibility():
    left = Annotation(
        "e",
        "box",
        0,
        0,
        object_id="cup",
        stream_id="front",
        geometry={"x": 0, "y": 0, "width": 10, "height": 10},
    )
    right = Annotation(
        "e",
        "box",
        2,
        2,
        object_id="cup",
        stream_id="front",
        geometry={"x": 20, "y": 10, "width": 20, "height": 10},
    )
    frames = [asdict(left), asdict(right)]
    result = box_at(frames, 1)
    assert result["geometry"] == {"x": 10, "y": 5, "width": 15, "height": 10}
    assert result["origin"] == "interpolated"
    assert result["source_ids"] == [left.id, right.id]
    assert box_at(frames, 3) is None
    frames[1]["attributes"]["outside"] = True
    assert box_at(frames, 1) is None


def test_gr00t_rejects_incorrect_modality(demo, tmp_path):
    modality = {
        "state": {"arm": {"start": 0, "end": 99}},
        "action": {"arm": {"start": 0, "end": 3}},
        "video": {
            "front": {"original_key": "observation.images.front"},
            "wrist": {"original_key": "observation.images.wrist"},
        },
    }
    with pytest.raises(ValueError, match="dimension slice"):
        demo.export_lerobot(
            tmp_path / "bad", version="v2.1", modality=modality, image_statistics=False
        )
    assert not (tmp_path / "bad").exists()
