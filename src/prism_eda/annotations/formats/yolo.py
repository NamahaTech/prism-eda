"""Ultralytics detection/segmentation directories. No downloads or YAML execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..exchange import export_directory, safe_path
from .common import annotation, commit, finish, image_records, prepare, write_images

if TYPE_CHECKING:
    from ..project import AnnotationProject


def import_yolo(
    project: AnnotationProject, source: str | Path, *, task: str = "detect"
) -> list[str]:
    if task not in {"detect", "segment"}:
        raise ValueError("YOLO task must be detect or segment")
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
                    if any(not 0 <= v <= 1 for v in coords):
                        raise ValueError(
                            "YOLO coordinates must be finite and normalized to [0,1]"
                        )
                    if task == "detect":
                        if len(coords) != 4:
                            raise ValueError(
                                "Detection rows require class cx cy width height"
                            )
                        cx, cy, w, h = coords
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
    if task not in {"detect", "segment"}:
        raise ValueError("YOLO task must be detect or segment")
    snapshot, streams, annotations, losses = prepare(
        project, {"box" if task == "detect" else "polygon"}, allow_lossy, episode_ids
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
                if task == "detect":
                    coords = [
                        (g["x"] + g["width"] / 2) / w,
                        (g["y"] + g["height"] / 2) / h,
                        g["width"] / w,
                        g["height"] / h,
                    ]
                else:
                    coords = [v for p in g["points"] for v in (p[0] / w, p[1] / h)]
                lines.append(
                    str(classes.index(a["label"]))
                    + " "
                    + " ".join(format(v, ".17g") for v in coords)
                )
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        # JSON is a YAML subset; avoids adding a serializer dependency to exports.
        configuration = {
            "names": classes,
            **{split: f"images/{split}" for split in sorted(set(splits.values()))},
        }
        (stage / "data.yaml").write_text(json.dumps(configuration, indent=2) + "\n")
        finish(stage, snapshot, names, losses, f"Ultralytics YOLO {task}")
    return Path(destination).resolve()
