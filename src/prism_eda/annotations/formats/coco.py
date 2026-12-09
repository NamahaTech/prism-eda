"""COCO boxes, polygons, RLE masks and named keypoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exchange import export_directory, write_json
from .common import annotation, commit, finish, image_records, prepare, write_images
from .geometry import from_coco_rle, mask_bounds, pose_box, skeleton, to_coco_rle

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
        stream = streams[a["image_id"]]
        category = next(c for c in data["categories"] if c["id"] == a["category_id"])
        segmentation = a.get("segmentation", [])
        if isinstance(segmentation, dict):
            kind, geometry = (
                "mask",
                from_coco_rle(segmentation, stream["width"], stream["height"]),
            )
        elif segmentation:
            if (
                len(segmentation) != 1
                or len(segmentation[0]) < 6
                or len(segmentation[0]) % 2
            ):
                raise ValueError(
                    "COCO import supports one polygon component per instance; use RLE "
                    "for multipart masks"
                )
            coords = segmentation[0]
            kind, geometry = (
                "polygon",
                {"points": [coords[i : i + 2] for i in range(0, len(coords), 2)]},
            )
        else:
            x, y, w, h = a["bbox"]
            kind, geometry = "box", {"x": x, "y": y, "width": w, "height": h}
        if "keypoints" in a:
            coords = a["keypoints"]
            if not coords or len(coords) % 3:
                raise ValueError("COCO keypoints require x,y,visibility triples")
            pose = {
                "points": [coords[i : i + 3] for i in range(0, len(coords), 3)],
                "names": category["keypoints"],
                "edges": [[i - 1 for i in e] for e in category.get("skeleton", [])],
                "bbox": a["bbox"],
            }
            skeleton(pose)
            if a.get("num_keypoints", sum(p[2] > 0 for p in pose["points"])) != sum(
                p[2] > 0 for p in pose["points"]
            ):
                raise ValueError("COCO num_keypoints disagrees with visibility flags")
            if segmentation:
                pose["instance_geometry"] = {"kind": kind, "geometry": geometry}
            kind, geometry = "keypoints", pose
        if a.get("iscrowd", 0) not in (0, 1):
            raise ValueError("COCO iscrowd must be zero or one")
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
                "keypoints",
                "num_keypoints",
            }
        }
        if a.get("iscrowd"):
            extra["iscrowd"] = 1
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
        project,
        {"box", "polygon", "mask", "keypoints"},
        allow_lossy,
        episode_ids,
        preserved_attributes=frozenset({"iscrowd"}),
    )
    categories = {
        name: i + 1 for i, name in enumerate(sorted({a["label"] for a in annotations}))
    }
    image_ids = {s["id"]: i + 1 for i, s in enumerate(streams)}
    schemas: dict[str, tuple[list[str], list[list[int]]]] = {}
    rows: list[dict[str, Any]] = []
    for i, a in enumerate(annotations):
        g = a["geometry"]
        pose_fields: dict[str, Any] = {}
        segmentation: Any
        box: Any
        if a["kind"] == "keypoints":
            schema = skeleton(g)
            if a["label"] in schemas and schemas[a["label"]] != schema:
                raise ValueError("Inconsistent skeleton schema within a COCO category")
            schemas[a["label"]] = schema
            box = pose_box(g)
            area, segmentation = box[2] * box[3], []
            points = [list(p) if len(p) == 3 else [*p, 2] for p in g["points"]]
            pose_fields = {
                "keypoints": [v for p in points for v in p],
                "num_keypoints": sum(p[2] > 0 for p in points),
            }
            instance = g.get("instance_geometry")
            if instance:
                if instance["kind"] == "mask":
                    segmentation = to_coco_rle(instance["geometry"])
                    _, area = mask_bounds(instance["geometry"])
                else:
                    pts = instance["geometry"]["points"]
                    segmentation = [[v for p in pts for v in p]]
                    area = (
                        abs(
                            sum(
                                p[0] * q[1] - q[0] * p[1]
                                for p, q in zip(pts, pts[1:] + pts[:1])
                            )
                        )
                        / 2
                    )
        elif a["kind"] == "mask":
            box, area = mask_bounds(g)
            segmentation = to_coco_rle(g)
        elif a["kind"] == "box":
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
                "iscrowd": a["attributes"].get("iscrowd", 0),
                **pose_fields,
            }
        )
    for a in annotations:
        if "flip_idx" in a["geometry"]:
            losses.append(
                {"id": a["id"], "reason": "flip mapping retained only in sidecar"}
            )
    if losses and not allow_lossy:
        raise ValueError("COCO conversion would lose semantics; use allow_lossy=True")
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
                    {
                        "id": cid,
                        "name": name,
                        **(
                            {
                                "keypoints": schemas[name][0],
                                "skeleton": [
                                    [i + 1 for i in e] for e in schemas[name][1]
                                ],
                            }
                            if name in schemas
                            else {}
                        ),
                    }
                    for name, cid in categories.items()
                ],
                "annotations": rows,
            },
        )
        finish(
            stage,
            snapshot,
            names,
            losses,
            "COCO instances and keypoints: boxes, polygons, RLE masks, skeletons",
        )
    return Path(destination).resolve()
