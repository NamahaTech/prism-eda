"""CVAT XML shapes shared by image and video interchange."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import (
    dimensions,
    mask_bounds,
    native_mask,
    runs_decode,
    runs_encode,
    skeleton,
)


def parse_xml(raw: bytes) -> ET.Element:
    if (
        len(raw) > 64 * 1024 * 1024
        or b"<!DOCTYPE" in raw.upper()
        or b"<!ENTITY" in raw.upper()
        or b"\x00" in raw
    ):
        raise ValueError("CVAT XML must be UTF-8, <=64 MiB, without DTDs or entities")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("Invalid CVAT XML") from exc


def read_xml(source: Path) -> ET.Element:
    if source.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("CVAT XML exceeds 64 MiB")
    tree = parse_xml(source.read_bytes())
    if tree.tag != "annotations" or tree.findtext("version") != "1.1":
        raise ValueError("Expected CVAT XML version 1.1")
    if tree.findtext("meta/task/flipped", "False").lower() == "true":
        raise ValueError("Normalize flipped CVAT media before import")
    return tree


def schemas_from_xml(tree: ET.Element) -> dict[str, dict[str, Any]]:
    schemas = {}
    for label in tree.findall(".//labels/label"):
        if label.findtext("type") != "skeleton":
            continue
        name = label.findtext("name")
        svg = parse_xml(("<svg>" + (label.findtext("svg") or "") + "</svg>").encode())
        nodes = [n for n in svg.iter() if n.get("data-label-name") is not None]
        names = [n.attrib["data-label-name"] for n in nodes]
        node_ids = [n.attrib["data-node-id"] for n in nodes]
        if (
            not names
            or len(set(names)) != len(names)
            or len(set(node_ids)) != len(node_ids)
        ):
            raise ValueError("CVAT skeleton SVG must name unique nodes")
        edges = []
        for edge in svg.iter():
            if edge.get("data-type") == "edge":
                try:
                    edges.append(
                        [
                            node_ids.index(edge.attrib[k])
                            for k in ("data-node-from", "data-node-to")
                        ]
                    )
                except (ValueError, KeyError) as exc:
                    raise ValueError(
                        "CVAT skeleton edge references an unknown node"
                    ) from exc
        if name in schemas:
            raise ValueError("Duplicate CVAT skeleton label")
        schemas[str(name)] = {"names": names, "edges": edges}
    return schemas


def flag(shape: ET.Element, key: str, default: str = "0") -> bool:
    value = shape.get(key, default)
    if value not in {"0", "1"}:
        raise ValueError(f"CVAT {key} must be zero or one")
    return value == "1"


def read_shape(
    shape: ET.Element,
    label: str,
    width: int,
    height: int,
    schemas: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    geometry: dict[str, Any]
    permitted = {"attribute", "points"} if shape.tag == "skeleton" else {"attribute"}
    if any(c.tag not in permitted for c in shape):
        raise ValueError("Unsupported nested CVAT shape content")
    attrs: dict[str, Any] = {}
    values = {a.attrib["name"]: a.text or "" for a in shape.findall("attribute")}
    if len(values) != len(shape.findall("attribute")):
        raise ValueError("Duplicate CVAT attribute")
    if values:
        attrs["cvat_attributes"] = values
    flags = {
        k: shape.attrib[k]
        for k in ("occluded", "z_order", "group_id")
        if shape.get(k, "0") != "0"
    }
    flag(shape, "occluded")
    if flags:
        attrs["cvat_flags"] = flags
    if flag(shape, "outside"):
        attrs["outside"] = True
    if shape.tag == "box":
        x, y, r, b = [float(shape.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")]
        geometry = {"x": x, "y": y, "width": r - x, "height": b - y}
        angle = float(shape.get("rotation", "0"))
        if angle:
            geometry["angle"] = angle
        kind = "rotated_box" if angle else "box"
    elif shape.tag == "polygon":
        points = [
            [float(v) for v in p.split(",")] for p in shape.attrib["points"].split(";")
        ]
        if any(len(p) != 2 for p in points):
            raise ValueError("CVAT polygon vertices require x,y pairs")
        kind, geometry = "polygon", {"points": points}
    elif shape.tag == "mask":
        h, w = dimensions([height, width])
        left, top, cw, ch = [
            int(shape.attrib[k]) for k in ("left", "top", "width", "height")
        ]
        if left < 0 or top < 0 or left + cw > w or top + ch > h:
            raise ValueError("CVAT mask crop is outside the image")
        cropped = runs_decode(
            [int(v.strip()) for v in shape.attrib["rle"].split(",")], [ch, cw]
        )
        pixels = np.zeros((h, w), dtype=np.uint8)
        pixels[top : top + ch, left : left + cw] = cropped
        kind, geometry = "mask", native_mask(pixels)
    elif shape.tag == "skeleton":
        if label not in schemas:
            raise ValueError("CVAT skeleton needs a labeled SVG schema")
        schema = schemas[label]
        children = {p.attrib["label"]: p for p in shape.findall("points")}
        if len(children) != len(shape.findall("points")) or set(children) != set(
            schema["names"]
        ):
            raise ValueError("CVAT skeleton point labels do not match its schema")
        points, keyframes, child_attrs = [], [], []
        for name in schema["names"]:
            child = children[name]
            if any(c.tag != "attribute" for c in child):
                raise ValueError("Unsupported skeleton node content")
            if len({c.get("name") for c in child}) != len(child):
                raise ValueError("Duplicate skeleton node attributes")
            xy = [float(v) for v in child.attrib["points"].split(",")]
            if len(xy) != 2:
                raise ValueError("Each CVAT skeleton node must contain one point")
            visibility = (
                0 if flag(child, "outside") else 1 if flag(child, "occluded") else 2
            )
            points.append([*xy, visibility])
            keyframes.append(flag(child, "keyframe", shape.get("keyframe", "1")))
            child_attrs.append(
                {a.attrib["name"]: a.text or "" for a in child.findall("attribute")}
            )
        kind, geometry = "keypoints", {"points": points, **schema}
        if "frame" in shape.attrib:
            attrs["cvat_point_keyframes"] = keyframes
        if any(child_attrs):
            attrs["cvat_point_attributes"] = child_attrs
        if all(p[2] == 0 for p in points) and "frame" in shape.attrib:
            attrs["outside"] = True
    elif shape.tag == "tag":
        kind, geometry = "classification", {}
    else:
        raise ValueError(f"Unsupported CVAT shape: {shape.tag}")
    return kind, geometry, attrs


def write_labels(task: ET.Element, annotations: list[dict[str, Any]]) -> None:
    labels = ET.SubElement(task, "labels")
    for name in sorted({a["label"] for a in annotations}):
        selected = [a for a in annotations if a["label"] == name]
        poses = [a for a in selected if a["kind"] == "keypoints"]
        label = ET.SubElement(labels, "label")
        ET.SubElement(label, "name").text = name
        ET.SubElement(label, "type").text = "skeleton" if poses else "any"
        attributes = ET.SubElement(label, "attributes")
        attribute_names = {
            k for a in selected for k in a["attributes"].get("cvat_attributes", {})
        }
        for attribute_name in sorted(attribute_names):
            att = ET.SubElement(attributes, "attribute")
            for key, value in {
                "name": attribute_name,
                "mutable": "True",
                "input_type": "text",
                "default_value": "",
                "values": "",
            }.items():
                ET.SubElement(att, key).text = value
        if not poses:
            continue
        names, edges = skeleton(poses[0]["geometry"])
        if len(poses) != len(selected) or any(
            skeleton(a["geometry"]) != (names, edges) for a in poses
        ):
            raise ValueError("CVAT label must have one consistent skeleton schema")
        svg = ET.Element("svg")
        for i, point_name in enumerate(names):
            ET.SubElement(
                svg,
                "circle",
                {
                    "r": "1.5",
                    "cx": str(10 + i * 10),
                    "cy": "20",
                    "data-type": "element node",
                    "data-node-id": str(i + 1),
                    "data-element-id": str(i + 1),
                    "data-label-name": point_name,
                },
            )
        for a, b in edges:
            ET.SubElement(
                svg,
                "line",
                {
                    "x1": str(10 + a * 10),
                    "x2": str(10 + b * 10),
                    "y1": "20",
                    "y2": "20",
                    "data-type": "edge",
                    "data-node-from": str(a + 1),
                    "data-node-to": str(b + 1),
                },
            )
        ET.SubElement(label, "svg").text = "".join(
            ET.tostring(c, encoding="unicode") for c in svg
        )
        for point_index, point_name in enumerate(names):
            sub = ET.SubElement(labels, "label")
            ET.SubElement(sub, "name").text = point_name
            ET.SubElement(sub, "type").text = "points"
            ET.SubElement(sub, "parent").text = name
            child_definitions = ET.SubElement(sub, "attributes")
            child_names = {
                key
                for a in poses
                for key in a["attributes"].get(
                    "cvat_point_attributes", [{}] * len(names)
                )[point_index]
            }
            for key in sorted(child_names):
                definition = ET.SubElement(child_definitions, "attribute")
                for field, value in {
                    "name": key,
                    "mutable": "True",
                    "input_type": "text",
                    "default_value": "",
                    "values": "",
                }.items():
                    ET.SubElement(definition, field).text = value


def write_shape(
    parent: ET.Element, a: dict[str, Any], *, frame: int | None = None
) -> None:
    g, kind = a["geometry"], a["kind"]
    attrs = {"label": a["label"], "source": "manual", "occluded": "0", "z_order": "0"}
    flags = a["attributes"].get("cvat_flags", {})
    if set(flags) - {"occluded", "z_order", "group_id"}:
        raise ValueError("Unsupported CVAT flags")
    if str(flags.get("occluded", "0")) not in {"0", "1"} or any(
        not str(flags.get(k, "0")).isdigit() for k in ("z_order", "group_id")
    ):
        raise ValueError("Invalid CVAT flag values")
    attrs.update({k: str(v) for k, v in flags.items()})
    if frame is not None:
        attrs.pop("label")
        attrs.pop("source")
        attrs.update(
            {
                "frame": str(frame),
                "outside": str(int(bool(a["attributes"].get("outside")))),
                "keyframe": str(
                    int(
                        a["attributes"].get(
                            "cvat_keyframe", a["origin"] != "interpolated"
                        )
                    )
                ),
            }
        )
    if kind in {"box", "rotated_box"}:
        attrs.update(
            {
                "xtl": str(g["x"]),
                "ytl": str(g["y"]),
                "xbr": str(g["x"] + g["width"]),
                "ybr": str(g["y"] + g["height"]),
                "rotation": str(g.get("angle", 0)),
            }
        )
        shape = ET.SubElement(parent, "box", attrs)
    elif kind == "polygon":
        attrs["points"] = ";".join(f"{p[0]},{p[1]}" for p in g["points"])
        shape = ET.SubElement(parent, "polygon", attrs)
    elif kind == "mask":
        box, _ = mask_bounds(g)
        x, y, w, h = box
        pixels = runs_decode(g["counts"], g["size"])[y : y + h, x : x + w]
        attrs.update(dict(zip(("left", "top", "width", "height"), map(str, box))))
        attrs["rle"] = ", ".join(map(str, runs_encode(pixels)))
        shape = ET.SubElement(parent, "mask", attrs)
    elif kind == "keypoints":
        names, _ = skeleton(g)
        shape = ET.SubElement(parent, "skeleton", attrs)
        for i, (name, point) in enumerate(zip(names, g["points"])):
            visibility = point[2] if len(point) > 2 else 2
            props = {
                "label": name,
                "points": f"{point[0]},{point[1]}",
                "outside": str(
                    int(visibility == 0 or bool(a["attributes"].get("outside")))
                ),
                "occluded": str(int(visibility == 1)),
            }
            if frame is not None:
                props["keyframe"] = str(
                    int(
                        a["attributes"].get(
                            "cvat_point_keyframes",
                            [attrs["keyframe"] == "1"] * len(names),
                        )[i]
                    )
                )
            child = ET.SubElement(shape, "points", props)
            for k, v in (
                a["attributes"]
                .get("cvat_point_attributes", [{}] * len(names))[i]
                .items()
            ):
                ET.SubElement(child, "attribute", {"name": k}).text = str(v)
    elif kind == "classification" and frame is None:
        shape = ET.SubElement(parent, "tag", attrs)
    else:
        raise ValueError(f"Unsupported CVAT shape: {kind}")
    for k, v in a["attributes"].get("cvat_attributes", {}).items():
        ET.SubElement(shape, "attribute", {"name": k}).text = str(v)
