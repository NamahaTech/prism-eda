from dataclasses import asdict, replace

import pytest
from PIL import Image

from prism_eda.annotations import Annotation, AnnotationProject, ConflictError
from prism_eda.annotations.exchange import import_native


@pytest.fixture
def scene(tmp_path):
    project = AnnotationProject.create(tmp_path / "project")
    episode = project.add_episode("Pick the cup", 10, task="Put the cup on the tray")
    path = tmp_path / "image.png"
    Image.new("RGB", (100, 80), (80, 130, 150)).save(path)
    stream = project.add_media(episode.id, path)
    return project, episode, stream


def test_transactional_hierarchy_and_recovery(scene):
    project, episode, _ = scene
    parent = Annotation(episode.id, "task", 0, 8, label="Move cup")
    child = Annotation(episode.id, "segment", 2, 4, label="Grasp", parent_id=parent.id)
    project.edit([{"type": "annotation", **asdict(a)} for a in (parent, child)])
    revision = project.revision
    with pytest.raises(ValueError, match="Child interval"):
        project.put(replace(parent, end=3))
    assert project.revision == revision
    with pytest.raises(ValueError, match="parent_id"):
        project.delete(parent.id)
    reopened = AnnotationProject.open(project.root)
    assert reopened.get(child.id)["parent_id"] == parent.id
    assert reopened.undo()
    assert not reopened.records("annotation")
    assert reopened.redo()
    assert len(reopened.records("annotation")) == 2
    with pytest.raises(ConflictError):
        reopened.put(replace(child, label="Reach"), expected_revision=revision)
    assert reopened.undo()
    reopened.put(Annotation(episode.id, "event", 1, 1, label="Contact"))
    assert not reopened.redo()


@pytest.mark.parametrize(
    "kind,geometry",
    [
        ("box", {"x": 4, "y": 5, "width": 20, "height": 12}),
        ("rotated_box", {"x": 40, "y": 30, "width": 10, "height": 10, "angle": 45}),
        ("polygon", {"points": [[0, 0], [20, 10], [10, 20]]}),
        ("keypoints", {"points": [[10, 10, 2], [20, 20, 1]], "edges": [[0, 1]]}),
        ("mask", {"size": [80, 100], "order": "C", "counts": [5, 10, 7985]}),
        ("ocr", {"x": 1, "y": 2, "width": 20, "height": 10}),
    ],
)
def test_geometry_and_native_roundtrip(scene, tmp_path, kind, geometry):
    project, episode, stream = scene
    annotation = Annotation(
        episode.id, kind, 0, 0, stream_id=stream.id, geometry=geometry, text="CUP"
    )
    project.put(annotation)
    exported = project.export(tmp_path / "export", copy_media=True)
    restored = import_native(exported, tmp_path / "restored")
    assert restored.get(annotation.id)["geometry"] == geometry
    assert restored.get(stream.id)["path"].startswith(str(exported))
    with pytest.raises(FileExistsError):
        project.export(exported)


@pytest.mark.parametrize(
    "kind,geometry",
    [
        ("box", {"x": -1, "y": 0, "width": 20, "height": 20}),
        ("box", {"x": 0, "y": 0, "width": float("nan"), "height": 20}),
        ("rotated_box", {"x": 0, "y": 0, "width": 20, "height": 20, "angle": 45}),
        ("polygon", {"points": [[0, 0], [1, 1], [2, 2]]}),
        ("mask", {"size": [80, 100], "order": "C", "counts": [8000]}),
        ("keypoints", {"points": [[0, 0]], "edges": [[0, 4]]}),
    ],
)
def test_bad_geometry_never_persists(scene, kind, geometry):
    project, episode, stream = scene
    with pytest.raises(ValueError):
        project.put(
            Annotation(episode.id, kind, 0, 0, stream_id=stream.id, geometry=geometry)
        )
    assert not project.records("annotation")


def test_cross_episode_reference_and_cycle_rejected(scene):
    project, episode, stream = scene
    other = project.add_episode("Other", 10)
    with pytest.raises(ValueError, match="same episode"):
        project.put(
            Annotation(
                other.id,
                "box",
                0,
                0,
                stream_id=stream.id,
                geometry={"x": 1, "y": 1, "width": 2, "height": 2},
            )
        )
    a = Annotation(episode.id, "task", 0, 10, id="a", parent_id="b")
    b = Annotation(episode.id, "task", 0, 10, id="b", parent_id="a")
    with pytest.raises(ValueError, match="cycle"):
        project.edit([{"type": "annotation", **asdict(r)} for r in (a, b)])


def test_quality_union_lineage_and_clean_data(scene):
    project, episode, _ = scene
    project.put(Annotation(episode.id, "task", 0, 10, label="Move"))
    project.put(Annotation(episode.id, "segment", 2, 5, label="Lift"))
    result = project.profile()
    assert not result.findings
    assert result.evidence[0].value["episodes"][0]["activity_seconds"] == 10
    assert result.evidence[0].id == project.profile().evidence[0].id
    assert result.artifacts[0].evidence_ids == (result.evidence[0].id,)
    assert "prism" not in result.render_html(branding=False).lower()
    assert "prism" not in str(result.to_dict()).lower()


def test_portable_import_refuses_path_escape(scene, tmp_path):
    import json

    project, _, _ = scene
    path = project.export(tmp_path / "bundle", copy_media=True) / "project.json"
    data = json.loads(path.read_text())
    next(r for r in data["records"] if r["type"] == "stream")["path"] = "../../secret"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="escapes"):
        import_native(path.parent, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_uncommitted_process_exit_is_recovered(scene):
    import subprocess
    import sys

    project, _, _ = scene
    before = project.snapshot()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sqlite3,sys,os; "
            "db=sqlite3.connect(sys.argv[1]); "
            "db.execute('BEGIN IMMEDIATE'); "
            "db.execute('DELETE FROM records'); os._exit(0)",
            str(project.root / "annotations.sqlite3"),
        ],
        check=True,
    )
    assert AnnotationProject.open(project.root).snapshot() == before
