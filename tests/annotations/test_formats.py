"""External fixtures and round trips pin coordinates, atomicity and explicit loss."""

import json
from dataclasses import replace

import pytest
from PIL import Image

from prism_eda.annotations import Annotation, AnnotationProject
from prism_eda.annotations.exchange import import_native


@pytest.fixture
def image_project(tmp_path):
    media = tmp_path / "cup.png"
    Image.new("RGB", (120, 80), (80, 100, 140)).save(media)
    project = AnnotationProject.create(tmp_path / "project")
    episode = project.add_episode("cup", 0, split="train")
    stream = project.add_media(episode.id, media)
    project.put(
        Annotation(
            episode.id,
            "box",
            0,
            0,
            label="cup",
            stream_id=stream.id,
            geometry={"x": 12, "y": 8, "width": 60, "height": 40},
        )
    )
    return project, episode, stream


@pytest.mark.parametrize(
    "format,filename",
    [("coco", "annotations.json"), ("yolo", "data.yaml"), ("cvat", "annotations.xml")],
)
def test_external_export_roundtrip_and_portable_native(
    image_project, tmp_path, format, filename
):
    if format == "yolo":
        pytest.importorskip("yaml")
    project, episode, stream = image_project
    before = project.snapshot()
    destination = project.export_images(tmp_path / format, format=format)
    restored = AnnotationProject.create(tmp_path / "restored")
    restored.import_images(destination / filename, format=format)
    a = restored.records("annotation")[0]
    assert a["kind"] == "box" and a["label"] == "cup"
    assert a["geometry"] == pytest.approx({"x": 12, "y": 8, "width": 60, "height": 40})
    native = import_native(destination, tmp_path / "native")
    assert native.get(episode.id) == project.get(episode.id)
    assert native.records("annotation") == project.records("annotation")
    assert project.snapshot() == before
    assert (
        json.loads((destination / "conversion-report.json").read_text())["losses"] == []
    )
    with pytest.raises(FileExistsError):
        project.export_images(destination, format=format)


@pytest.mark.parametrize(
    "format,filename",
    [("coco", "annotations.json"), ("yolo", "data.yaml"), ("cvat", "annotations.xml")],
)
def test_polygon_roundtrip(image_project, tmp_path, format, filename):
    if format == "yolo":
        pytest.importorskip("yaml")
    project, episode, stream = image_project
    project.delete(project.records("annotation")[0]["id"])
    points = [[12, 8], [72, 8], [60, 48]]
    project.put(
        Annotation(
            episode.id,
            "polygon",
            0,
            0,
            label="tray",
            stream_id=stream.id,
            geometry={"points": points},
        )
    )
    kwargs = {"task": "segment"} if format == "yolo" else {}
    folder = project.export_images(tmp_path / "out", format=format, **kwargs)
    target = AnnotationProject.create(tmp_path / "target")
    target.import_images(folder / filename, format=format, **kwargs)
    assert target.records("annotation")[0]["geometry"]["points"] == points


def test_coco_external_pixel_fixture_and_atomic_failure(tmp_path):
    Image.new("RGB", (100, 50)).save(tmp_path / "a.png")
    data = {
        "images": [{"id": 42, "file_name": "a.png", "width": 100, "height": 50}],
        "categories": [{"id": 7, "name": "cup"}],
        "annotations": [
            {
                "id": 101,
                "image_id": 42,
                "category_id": 7,
                "bbox": [10, 5, 30, 20],
                "iscrowd": 0,
            }
        ],
    }
    path = tmp_path / "instances.json"
    path.write_text(json.dumps(data))
    p = AnnotationProject.create(tmp_path / "project")
    p.import_images(path, format="coco")
    assert p.records("annotation")[0]["geometry"]["width"] == 30
    assert p.undo() and not p.records()
    data["annotations"].append(
        {"id": 102, "image_id": 42, "category_id": 7, "bbox": [99, 0, 30, 20]}
    )
    path.write_text(json.dumps(data))
    before = p.snapshot()
    with pytest.raises(ValueError):
        p.import_images(path, format="coco")
    assert p.snapshot() == before
    data["images"][0]["file_name"] = "../outside.png"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="escapes"):
        p.import_images(path, format="coco")


def test_yolo_external_normalized_fixture(tmp_path):
    pytest.importorskip("yaml")
    (tmp_path / "images/train").mkdir(parents=True)
    (tmp_path / "labels/train").mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(tmp_path / "images/train/a.png")
    (tmp_path / "labels/train/a.txt").write_text("0 0.5 0.4 0.2 0.2\n")
    config = tmp_path / "data.yaml"
    config.write_text("train: images/train\nnames:\n  0: cup\n")
    p = AnnotationProject.create(tmp_path / "p")
    p.import_images(config, format="yolo")
    assert p.records("annotation")[0]["geometry"] == pytest.approx(
        {"x": 80, "y": 30, "width": 40, "height": 20}
    )
    before = p.snapshot()
    (tmp_path / "labels/train/a.txt").write_text("0 nan .4 .2 .2")
    with pytest.raises(ValueError, match="normalized"):
        p.import_images(config, format="yolo")
    assert p.snapshot() == before


def test_cvat_rotated_and_tag(image_project, tmp_path):
    p, e, s = image_project
    p.put(
        Annotation(
            e.id,
            "rotated_box",
            0,
            0,
            label="tray",
            stream_id=s.id,
            geometry={"x": 40, "y": 30, "width": 20, "height": 10, "angle": 30},
        )
    )
    p.put(Annotation(e.id, "classification", 0, 0, label="indoor", stream_id=s.id))
    folder = p.export_images(tmp_path / "out", format="cvat")
    target = AnnotationProject.create(tmp_path / "target")
    target.import_images(folder / "annotations.xml", format="cvat")
    assert {a["kind"] for a in target.records("annotation")} == {
        "box",
        "rotated_box",
        "classification",
    }
    assert (
        next(a for a in target.records("annotation") if a["kind"] == "rotated_box")[
            "geometry"
        ]["angle"]
        == 30
    )


def test_losses_require_acknowledgement_and_sidecar(image_project, tmp_path):
    p, e, s = image_project
    p.put(Annotation(e.id, "caption", 0, 0, text="Cup on a tray", stream_id=s.id))
    destination = tmp_path / "out"
    with pytest.raises(ValueError, match="lose semantics"):
        p.export_images(destination, format="coco")
    assert not destination.exists()
    p.export_images(destination, format="coco", allow_lossy=True)
    report = json.loads((destination / "conversion-report.json").read_text())
    assert len(report["losses"]) == 1
    assert len(json.loads((destination / "project.json").read_text())["records"]) == 4


def test_image_plane_and_unsupported_cvat(tmp_path, image_project):
    xml = tmp_path / "annotations.xml"
    p, _, _ = image_project
    before = p.snapshot()
    for payload in (
        '<!DOCTYPE annotations [<!ENTITY x "bad">]><annotations/>',
        '<annotations><version>1.1</version><track id="1"/></annotations>',
    ):
        xml.write_text(payload)
        with pytest.raises(ValueError):
            p.import_images(xml, format="cvat")
        assert p.snapshot() == before
    im = Image.new("RGB", (10, 20))
    exif = Image.Exif()
    exif[274] = 6
    im.save(tmp_path / "rotated.jpg", exif=exif)
    coco = tmp_path / "coco.json"
    coco.write_text(
        json.dumps(
            {
                "categories": [],
                "annotations": [],
                "images": [
                    {"id": 0, "file_name": "rotated.jpg", "width": 10, "height": 20}
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="EXIF"):
        p.import_images(coco, format="coco")


def test_yolo_needs_explicit_split(image_project, tmp_path):
    p, e, _ = image_project
    p.put(replace(e, split="unassigned"))
    with pytest.raises(ValueError, match="Assign train"):
        p.export_images(tmp_path / "out", format="yolo")


def test_import_refuses_symlink_escape(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    Image.new("RGB", (20, 20)).save(tmp_path / "outside.png")
    (root / "alias.png").symlink_to(tmp_path / "outside.png")
    source = root / "annotations.json"
    source.write_text(
        json.dumps(
            {
                "categories": [],
                "annotations": [],
                "images": [
                    {"id": 1, "file_name": "alias.png", "width": 20, "height": 20}
                ],
            }
        )
    )
    p = AnnotationProject.create(tmp_path / "p")
    with pytest.raises(ValueError, match="escapes"):
        p.import_images(source, format="coco")
    assert not p.records()


def test_unsupported_coco_mask_and_multipart_are_atomic(tmp_path):
    Image.new("RGB", (20, 20)).save(tmp_path / "image.png")
    path = tmp_path / "annotations.json"
    p = AnnotationProject.create(tmp_path / "p")
    for segmentation in (
        {"size": [20, 20], "counts": [0, 400]},
        [[0, 0, 10, 0, 10, 10], [10, 10, 20, 10, 20, 20]],
    ):
        path.write_text(
            json.dumps(
                {
                    "images": [
                        {"id": 1, "file_name": "image.png", "width": 20, "height": 20}
                    ],
                    "categories": [{"id": 1, "name": "cup"}],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "bbox": [0, 0, 20, 20],
                            "segmentation": segmentation,
                        }
                    ],
                }
            )
        )
        with pytest.raises(ValueError):
            p.import_images(path, format="coco")
        assert p.revision == 0 and not p.records()
