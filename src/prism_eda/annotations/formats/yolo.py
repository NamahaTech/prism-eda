"""Ultralytics detect, segment and pose. No downloads or YAML execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exchange import export_directory, safe_path
from .common import annotation, commit, finish, image_records, prepare, write_images
from .geometry import pose_box, skeleton

if TYPE_CHECKING:
    from ..project import AnnotationProject


def import_yolo(
    project: AnnotationProject, source: str | Path, *, task: str = "detect"
) -> list[str]:
    if task not in {"detect", "segment", "pose"}:
        raise ValueError("YOLO task must be detect, segment or pose")
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "YOLO YAML import needs pip install 'prism-eda[annotation-io]'"
        ) from exc
    revision = project.revision
    config = Path(source).expanduser().resolve()
    try:
        data = yaml.safe_load(config.read_text())
    except yaml.YAMLError as exc:
        raise ValueError("Invalid YOLO YAML configuration") from exc
    if not isinstance(data, dict):
        raise ValueError("YOLO configuration must be a mapping")
    root = safe_path(config.parent, data.get("path") or ".")
    names = data["names"]
    if isinstance(names, dict):
        if set(names) != set(range(len(names))):
            raise ValueError(
                "YOLO class IDs must be consecutive integers starting at zero"
            )
        names = [names[i] for i in range(len(names))]
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("YOLO names must be unique nonempty class names")
    count, dims = 0, 0
    if task == "pose":
        shape = data.get("kpt_shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or type(shape[0]) is not int
            or not 1 <= shape[0] <= 1000
            or shape[1] not in (2, 3)
        ):
            raise ValueError("YOLO pose needs kpt_shape=[count,2|3], count <=1000")
        count, dims = shape
    records, seen = [], set()
    for split in ("train", "val", "test"):
        entries = data.get(split)
        if not entries:
            continue
        if isinstance(entries, str):
            entries = [entries]
        if not isinstance(entries, list) or any(
            not isinstance(e, str) for e in entries
        ):
            raise ValueError("YOLO splits must name image directories")
        for entry in entries:
            directory = safe_path(root, entry)
            if not directory.is_dir():
                raise ValueError(
                    "YOLO import supports directory splits, not text lists or URLs"
                )
            files = sorted(
                p
                for p in directory.rglob("*")
                if p.suffix.lower()
                in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
            )
            for path in files:
                path = safe_path(root, str(path.relative_to(root)))
                if path in seen:
                    raise ValueError(
                        "Image appears more than once or crosses dataset splits"
                    )
                seen.add(path)
                relative = path.relative_to(root)
                parts = list(relative.parts)
                if "images" not in parts:
                    raise ValueError(
                        "YOLO image paths must contain an images directory"
                    )
                parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
                label_path = safe_path(root, str(Path(*parts).with_suffix(".txt")))
                group = image_records(root, str(relative), split=split)
                records.extend(group)
                s = group[1]
                lines = (
                    label_path.read_text().splitlines() if label_path.exists() else []
                )
                for line in lines:
                    if not line.strip():
                        continue
                    values = line.split()
                    category = int(values[0])
                    if not 0 <= category < len(names):
                        raise ValueError("YOLO label has unknown class ID")
                    coords = [float(v) for v in values[1:]]
                    normalized = (
                        coords[:4]
                        + [
                            v
                            for i, v in enumerate(coords[4:])
                            if dims != 3 or i % 3 != 2
                        ]
                        if task == "pose"
                        else coords
                    )
                    if any(not 0 <= v <= 1 for v in normalized):
                        raise ValueError(
                            "YOLO coordinates must be finite and normalized to [0,1]"
                        )
                    geometry: dict[str, Any]
                    if task in {"detect", "pose"}:
                        if len(coords) != 4 + (count * dims if task == "pose" else 0):
                            raise ValueError(
                                "Detection rows require class cx cy width height"
                            )
                        cx, cy, w, h = coords[:4]
                        kind, geometry = (
                            "box",
                            {
                                "x": (cx - w / 2) * s["width"],
                                "y": (cy - h / 2) * s["height"],
                                "width": w * s["width"],
                                "height": h * s["height"],
                            },
                        )
                    else:
                        if len(coords) < 6 or len(coords) % 2:
                            raise ValueError(
                                "Segmentation rows require at "
                                "least three coordinate pairs"
                            )
                        kind, geometry = (
                            "polygon",
                            {
                                "points": [
                                    [
                                        coords[i] * s["width"],
                                        coords[i + 1] * s["height"],
                                    ]
                                    for i in range(0, len(coords), 2)
                                ]
                            },
                        )
                    if task == "pose":
                        points = []
                        for i in range(4, len(coords), dims):
                            visibility = coords[i + 2] if dims == 3 else 2
                            if visibility not in (0, 1, 2):
                                raise ValueError(
                                    "YOLO keypoint visibility must be 0,1,2"
                                )
                            points.append(
                                [
                                    coords[i] * s["width"],
                                    coords[i + 1] * s["height"],
                                    int(visibility),
                                ]
                            )
                        schema = data.get("prism_skeletons", {}).get(str(category), {})
                        names_config = data.get("kpt_names", {})
                        point_names = names_config.get(
                            category,
                            names_config.get(
                                str(category), [f"point_{i + 1}" for i in range(count)]
                            ),
                        )
                        kind, geometry = (
                            "keypoints",
                            {
                                "points": points,
                                "names": point_names,
                                "edges": schema.get("edges", []),
                                "bbox": [
                                    geometry[k] for k in ("x", "y", "width", "height")
                                ],
                            },
                        )
                        skeleton(geometry)
                        if "flip_idx" in data:
                            if sorted(data["flip_idx"]) != list(range(count)):
                                raise ValueError(
                                    "YOLO flip_idx must be a keypoint permutation"
                                )
                            geometry["flip_idx"] = data["flip_idx"]
                    records.append(annotation(s, kind, names[category], geometry))
    if not seen:
        raise ValueError("No images found in YOLO directory splits")
    return commit(project, records, revision)


def export_yolo(
    project: AnnotationProject,
    destination: str | Path,
    *,
    task: str = "detect",
    allow_lossy: bool = False,
    episode_ids: list[str] | None = None,
) -> Path:
    if task not in {"detect", "segment", "pose"}:
        raise ValueError("YOLO task must be detect, segment or pose")
    snapshot, streams, annotations, losses = prepare(
        project,
        {{"detect": "box", "segment": "polygon", "pose": "keypoints"}[task]},
        allow_lossy,
        episode_ids,
    )
    classes = sorted({a["label"] for a in annotations})
    if not classes:
        raise ValueError("YOLO export requires at least one labeled instance")
    splits = {
        r["id"]: r["split"] for r in snapshot["records"] if r["type"] == "episode"
    }
    if any(split not in {"train", "val", "test"} for split in splits.values()):
        raise ValueError(
            "Assign train, val or test to every selected image "
            "episode before YOLO export"
        )
    schemas: dict[str, tuple[list[str], list[list[int]]]] = {}
    for a in annotations if task == "pose" else []:
        schema = skeleton(a["geometry"])
        if a["label"] in schemas and schemas[a["label"]] != schema:
            raise ValueError("YOLO pose class has inconsistent point order or edges")
        schemas[a["label"]] = schema
        if "instance_geometry" in a["geometry"]:
            losses.append(
                {
                    "id": a["id"],
                    "reason": "pose instance mask/polygon retained only in sidecar",
                }
            )
    if task == "pose" and not schemas:
        raise ValueError("YOLO pose export requires at least one skeleton")
    if schemas and len({len(v[0]) for v in schemas.values()}) != 1:
        raise ValueError(
            "YOLO pose requires a uniform number of keypoints across classes"
        )
    if losses and not allow_lossy:
        raise ValueError("YOLO conversion would lose semantics; use allow_lossy=True")
    with export_directory(destination) as stage:
        names = write_images(stage, streams)
        for s in streams:
            split = splits[s["episode_id"]]
            name = f"images/{split}/{s['id']}.png"
            (stage / "images" / split).mkdir(exist_ok=True)
            (stage / names[s["id"]]).rename(stage / name)
            names[s["id"]] = name
            label_path = stage / "labels" / split / f"{s['id']}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for a in annotations:
                if a["stream_id"] != s["id"]:
                    continue
                g, w, h = a["geometry"], s["width"], s["height"]
                if task in {"detect", "pose"}:
                    if task == "pose":
                        g = dict(zip(("x", "y", "width", "height"), pose_box(g)))
                    coords = [
                        (g["x"] + g["width"] / 2) / w,
                        (g["y"] + g["height"] / 2) / h,
                        g["width"] / w,
                        g["height"] / h,
                    ]
                else:
                    coords = [v for p in g["points"] for v in (p[0] / w, p[1] / h)]
                if task == "pose":
                    coords += [
                        v
                        for p in a["geometry"]["points"]
                        for v in (p[0] / w, p[1] / h, p[2] if len(p) > 2 else 2)
                    ]
                lines.append(
                    str(classes.index(a["label"]))
                    + " "
                    + " ".join(format(v, ".17g") for v in coords)
                )
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        # JSON is a YAML subset; avoids adding a serializer dependency to exports.
        configuration: dict[str, Any] = {
            "names": classes,
            **{split: f"images/{split}" for split in sorted(set(splits.values()))},
        }
        if task == "pose":
            configuration.update(
                {
                    "kpt_shape": [len(next(iter(schemas.values()))[0]), 3],
                    "kpt_names": {
                        str(classes.index(name)): schema[0]
                        for name, schema in schemas.items()
                    },
                    "prism_skeletons": {
                        str(classes.index(name)): {"edges": schema[1]}
                        for name, schema in schemas.items()
                    },
                }
            )
            flips = [a["geometry"].get("flip_idx") for a in annotations]
            if any(f is not None for f in flips):
                if any(f != flips[0] for f in flips):
                    raise ValueError("YOLO pose needs one shared flip_idx mapping")
                configuration["flip_idx"] = flips[0]
        (stage / "data.yaml").write_text(json.dumps(configuration, indent=2) + "\n")
        finish(stage, snapshot, names, losses, f"Ultralytics YOLO {task}")
    return Path(destination).resolve()
