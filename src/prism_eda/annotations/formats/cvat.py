"""CVAT for images 1.1 XML. Video tracks and unsupported shapes fail explicitly."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exchange import export_directory
from .common import annotation, commit, finish, image_records, prepare, write_images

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
    if source.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("CVAT XML exceeds the 64 MiB import limit")
    raw = source.read_bytes()
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper() or b"\x00" in raw:
        raise ValueError("XML entities, DTDs and non-UTF8 XML are not supported")
    try:
        tree = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("Invalid CVAT XML") from exc
    if tree.tag != "annotations" or tree.findtext("version") != "1.1":
        raise ValueError("Expected CVAT for images XML version 1.1")
    if any(child.tag not in {"version", "meta", "image"} for child in tree):
        raise ValueError("CVAT video tracks are not supported by the image adapter")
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
            geometry: dict[str, Any]
            if any(child.tag != "attribute" for child in shape):
                raise ValueError("Unsupported nested CVAT shape content")
            if shape.tag == "box":
                x, y, right, bottom = [
                    float(shape.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")
                ]
                geometry = {"x": x, "y": y, "width": right - x, "height": bottom - y}
                rotation = float(shape.get("rotation", "0"))
                kind = "rotated_box" if rotation else "box"
                if rotation:
                    geometry["angle"] = rotation
            elif shape.tag == "polygon":
                kind, geometry = (
                    "polygon",
                    {
                        "points": [
                            [float(v) for v in pair.split(",")]
                            for pair in shape.attrib["points"].split(";")
                        ]
                    },
                )
                if any(len(p) != 2 for p in geometry["points"]):
                    raise ValueError("CVAT polygon vertices require x,y pairs")
            elif shape.tag == "tag":
                kind, geometry = "classification", {}
            else:
                raise ValueError(f"Unsupported CVAT image shape: {shape.tag}")
            attrs: dict[str, Any] = {
                a.attrib["name"]: a.text or "" for a in shape.findall("attribute")
            }
            flags = {
                k: v
                for k, v in shape.attrib.items()
                if k in {"occluded", "group_id", "z_order"} and v != "0"
            }
            if flags:
                attrs["cvat_flags"] = flags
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
        {"box", "rotated_box", "polygon", "classification"},
        allow_lossy,
        episode_ids,
    )
    with export_directory(destination) as stage:
        names = write_images(stage, streams)
        tree = ET.Element("annotations")
        ET.SubElement(tree, "version").text = "1.1"
        task = ET.SubElement(ET.SubElement(tree, "meta"), "task")
        ET.SubElement(task, "mode").text = "annotation"
        ET.SubElement(task, "size").text = str(len(streams))
        labels = ET.SubElement(task, "labels")
        for name in sorted({a["label"] for a in annotations}):
            label = ET.SubElement(labels, "label")
            ET.SubElement(label, "name").text = name
            ET.SubElement(label, "type").text = "any"
            ET.SubElement(label, "attributes")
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
                g = a["geometry"]
                attrs = {"label": a["label"], "source": "manual"}
                if a["kind"] in {"box", "rotated_box"}:
                    attrs.update(
                        {
                            "xtl": str(g["x"]),
                            "ytl": str(g["y"]),
                            "xbr": str(g["x"] + g["width"]),
                            "ybr": str(g["y"] + g["height"]),
                            "rotation": str(g.get("angle", 0)),
                            "occluded": "0",
                            "z_order": "0",
                        }
                    )
                    ET.SubElement(im, "box", attrs)
                elif a["kind"] == "polygon":
                    attrs.update(
                        {
                            "points": ";".join(f"{p[0]},{p[1]}" for p in g["points"]),
                            "occluded": "0",
                            "z_order": "0",
                        }
                    )
                    ET.SubElement(im, "polygon", attrs)
                else:
                    ET.SubElement(im, "tag", attrs)
        ET.indent(tree)
        ET.ElementTree(tree).write(
            stage / "annotations.xml", encoding="utf-8", xml_declaration=True
        )
        finish(
            stage,
            snapshot,
            names,
            losses,
            "CVAT for images 1.1: boxes, rotated boxes, polygons, tags",
        )
    return Path(destination).resolve()
