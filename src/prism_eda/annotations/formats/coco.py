"""COCO instance boxes and single-component polygons in display pixels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exchange import export_directory, write_json
from .common import annotation, commit, finish, image_records, prepare, write_images

if TYPE_CHECKING:
    from ..project import AnnotationProject


def import_coco(
    project: AnnotationProject,
    source: str | Path,
    *,
    media_root: str | Path | None = None,
    split: str = "unassigned",
) -> list[str]:
    revision = project.revision
    path = Path(source).expanduser().resolve()
    root = Path(media_root).expanduser().resolve() if media_root else path.parent
    data = json.loads(path.read_text())
    categories = {c["id"]: c["name"] for c in data["categories"]}
    if len(categories) != len(data["categories"]) or len(
        set(categories.values())
    ) != len(categories):
        raise ValueError("COCO category IDs and names must be unique")
    records, streams = [], {}
    for im in data["images"]:
        if im["id"] in streams:
            raise ValueError("Duplicate COCO image ID")
        group = image_records(root, im["file_name"], im["width"], im["height"], split)
        streams[im["id"]] = group[1]
        records.extend(group)
    ids = set()
    for a in data["annotations"]:
        if a["id"] in ids:
            raise ValueError("Duplicate COCO annotation ID")
        ids.add(a["id"])
        if (
            a.get("keypoints")
            or a.get("iscrowd", 0)
            or isinstance(a.get("segmentation"), dict)
        ):
            raise ValueError(
                "COCO keypoints, crowd and RLE require another "
                "adapter; import refused without changing the project"
            )
        stream = streams[a["image_id"]]
        segmentation = a.get("segmentation", [])
        if segmentation:
            if (
                len(segmentation) != 1
                or len(segmentation[0]) < 6
                or len(segmentation[0]) % 2
            ):
                raise ValueError(
                    "COCO import supports one polygon component per instance"
                )
            coords = segmentation[0]
            kind, geometry = (
                "polygon",
                {"points": [coords[i : i + 2] for i in range(0, len(coords), 2)]},
            )
        else:
            x, y, w, h = a["bbox"]
            kind, geometry = "box", {"x": x, "y": y, "width": w, "height": h}
        extra = {
            k: v
            for k, v in a.items()
            if k
            not in {
                "id",
                "image_id",
                "category_id",
                "bbox",
                "area",
                "segmentation",
                "iscrowd",
            }
        }
        records.append(
            annotation(stream, kind, categories[a["category_id"]], geometry, extra)
        )
    return commit(project, records, revision)


def export_coco(
    project: AnnotationProject,
    destination: str | Path,
    *,
    allow_lossy: bool = False,
    episode_ids: list[str] | None = None,
) -> Path:
    snapshot, streams, annotations, losses = prepare(
        project, {"box", "polygon"}, allow_lossy, episode_ids
    )
    categories = {
        name: i + 1 for i, name in enumerate(sorted({a["label"] for a in annotations}))
    }
    image_ids = {s["id"]: i + 1 for i, s in enumerate(streams)}
    rows: list[dict[str, Any]] = []
    for i, a in enumerate(annotations):
        g = a["geometry"]
        if a["kind"] == "box":
            box = [g[k] for k in ("x", "y", "width", "height")]
            area, segmentation = box[2] * box[3], []
        else:
            points = g["points"]
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
            area = (
                abs(
                    sum(
                        p[0] * q[1] - q[0] * p[1]
                        for p, q in zip(points, points[1:] + points[:1])
                    )
                )
                / 2
            )
            segmentation = [[v for p in points for v in p[:2]]]
        rows.append(
            {
                "id": i + 1,
                "image_id": image_ids[a["stream_id"]],
                "category_id": categories[a["label"]],
                "bbox": box,
                "area": area,
                "segmentation": segmentation,
                "iscrowd": 0,
            }
        )
    with export_directory(destination) as stage:
        names = write_images(stage, streams)
        write_json(
            stage / "annotations.json",
            {
                "images": [
                    {
                        "id": image_ids[s["id"]],
                        "file_name": names[s["id"]],
                        "width": s["width"],
                        "height": s["height"],
                    }
                    for s in streams
                ],
                "categories": [
                    {"id": cid, "name": name} for name, cid in categories.items()
                ],
                "annotations": rows,
            },
        )
        finish(
            stage, snapshot, names, losses, "COCO instances: boxes and single polygons"
        )
    return Path(destination).resolve()
