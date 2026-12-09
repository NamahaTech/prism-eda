"""CVAT image XML with shared mask and skeleton geometry contracts."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

from ..exchange import export_directory
from .common import annotation, commit, finish, image_records, prepare, write_images
from .cvat_shapes import (
    read_shape,
    read_xml,
    schemas_from_xml,
    write_labels,
    write_shape,
)

if TYPE_CHECKING:
    from ..project import AnnotationProject


def import_cvat(
    project: AnnotationProject,
    source: str | Path,
    *,
    media_root: str | Path | None = None,
    split: str = "unassigned",
) -> list[str]:
    revision = project.revision
    source = Path(source).expanduser().resolve()
    tree = read_xml(source)
    if any(child.tag not in {"version", "meta", "image"} for child in tree):
        raise ValueError("Use import_cvat_video for CVAT video tracks")
    schemas = schemas_from_xml(tree)
    root = Path(media_root).expanduser().resolve() if media_root else source.parent
    records, seen = [], set()
    for im in tree.findall("image"):
        if im.attrib["id"] in seen:
            raise ValueError("Duplicate CVAT image ID")
        seen.add(im.attrib["id"])
        group = image_records(
            root,
            im.attrib["name"],
            int(im.attrib["width"]),
            int(im.attrib["height"]),
            split,
        )
        records.extend(group)
        for shape in im:
            kind, geometry, attrs = read_shape(
                shape,
                shape.attrib["label"],
                group[1]["width"],
                group[1]["height"],
                schemas,
            )
            records.append(
                annotation(group[1], kind, shape.attrib["label"], geometry, attrs)
            )
    return commit(project, records, revision)


def export_cvat(
    project: AnnotationProject,
    destination: str | Path,
    *,
    allow_lossy: bool = False,
    episode_ids: list[str] | None = None,
) -> Path:
    snapshot, streams, annotations, losses = prepare(
        project,
        {"box", "rotated_box", "polygon", "classification", "mask", "keypoints"},
        allow_lossy,
        episode_ids,
        preserved_attributes=frozenset(
            {"cvat_attributes", "cvat_flags", "cvat_point_attributes"}
        ),
    )
    for a in annotations:
        if a["kind"] == "keypoints" and any(
            key in a["geometry"] for key in ("bbox", "instance_geometry", "flip_idx")
        ):
            losses.append(
                {"id": a["id"], "reason": "pose region or flip mapping only in sidecar"}
            )
    if losses and not allow_lossy:
        raise ValueError("CVAT conversion would lose semantics; use allow_lossy=True")
    with export_directory(destination) as stage:
        names = write_images(stage, streams)
        tree = ET.Element("annotations")
        ET.SubElement(tree, "version").text = "1.1"
        task = ET.SubElement(ET.SubElement(tree, "meta"), "task")
        ET.SubElement(task, "mode").text = "annotation"
        ET.SubElement(task, "size").text = str(len(streams))
        write_labels(task, annotations)
        for i, s in enumerate(streams):
            im = ET.SubElement(
                tree,
                "image",
                {
                    "id": str(i),
                    "name": names[s["id"]],
                    "width": str(s["width"]),
                    "height": str(s["height"]),
                },
            )
            for a in annotations:
                if a["stream_id"] != s["id"]:
                    continue
                write_shape(im, a)
        ET.indent(tree)
        ET.ElementTree(tree).write(
            stage / "annotations.xml", encoding="utf-8", xml_declaration=True
        )
        finish(
            stage,
            snapshot,
            names,
            losses,
            "CVAT for images 1.1: boxes, polygons, masks, skeletons, tags",
        )
    return Path(destination).resolve()
