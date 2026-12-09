# COCO, YOLO and CVAT image interchange

This experimental source-checkout feature bridges the local annotation engine to
common image datasets. It does not require a GPU or contact a hosted labeling
service. Use `AnnotationProject.import_images()` / `export_images()` or the
**COCO / YOLO / CVAT** import button and image export choices in the local editor.

## Supported formats

| Format | Import and export | Not supported by this adapter |
| --- | --- | --- |
| COCO instances JSON | Pixel boxes; one polygon component per instance | RLE masks, crowd instances, multipart polygons, keypoints, captions, panoptic data |
| Ultralytics YOLO detection | Normalized class / center / width / height labels | Pose, oriented boxes, classification directory layouts |
| Ultralytics YOLO segmentation | Normalized polygon vertices | Brush masks, holes, multipart instances |
| CVAT for images 1.1 XML | Boxes, rotated boxes, polygons, image tags | Video tracks, masks, skeletons, points, polylines, ellipses, cuboids |

These are image adapters. They never extract video frames, interpolate tracks,
convert a mask into a polygon, or invent a robot action. Select image episodes
explicitly when a project also contains video or telemetry. The native project
and LeRobot adapters remain the path for robotics timelines.

The editor itself supports more annotation kinds than these interchange adapters.
Unsupported import content fails the whole import; it is never partially loaded.
Malformed geometry, unknown references, mismatched image dimensions, and duplicate
external IDs also fail before any project change. One successful import is one
undoable transaction, including all new episodes, streams, and labels.

## Install from the source checkout

```bash
python -m pip install -e '.[annotation-io]'
```

The optional extra installs PyYAML for safe parsing of YOLO configuration files.
COCO/CVAT and all exports need no new dependencies. Nothing is downloaded by an
adapter. YOLO's `download` field is never executed. Image paths must resolve inside
the explicitly selected media root; symlinks that escape it are refused.

## Import local labels

```python
from prism_eda.annotations import AnnotationProject

project = AnnotationProject.create("/data/annotation-project")
episodes = project.import_images(
    "/data/coco/instances_train.json",
    format="coco",
    media_root="/data/coco/images",
    split="train",
)
project.serve()
```

Each source image becomes one image episode. Media is referenced in place and
never overwritten. COCO category IDs can be sparse; category names become native
labels. Width/height are checked against the physical image. EXIF rotations or
mirrors must be normalized together with their labels before import, since these
formats do not unambiguously declare stored versus display coordinates.

```python
project.import_images("/data/yolo/data.yaml", format="yolo", task="detect")
project.import_images("/data/yolo-seg/data.yaml", format="yolo", task="segment")
project.import_images(
    "/data/cvat/annotations.xml", format="cvat",
    media_root="/data/cvat", split="val",
)
```

YOLO requires directory-based `train` / `val` / `test` entries, conventional
`images/...` and `labels/...` paths, and consecutive class IDs starting at zero.
A missing label file means an image with no objects, as in the upstream format.
Image-list text files, URLs, and roots outside the YAML directory are rejected.
Copy a dataset's configuration to its root if necessary. Specify `task` explicitly;
a polygon row is never guessed to be a detection box. Shared images across splits
are rejected. CVAT accepts UTF-8 XML up to 64 MiB and refuses DTD/entity declarations.

## Export and inspect conversions

```python
project.export_images("/data/coco-output", format="coco", episode_ids=episodes)
project.export_images("/data/yolo-output", format="yolo", task="detect",
                      episode_ids=episodes)
project.export_images("/data/cvat-output", format="cvat", episode_ids=episodes)
```

Exports create a new directory atomically and never overwrite an existing one.
Images are copied as display-oriented RGB PNGs with stable stream-ID filenames,
so duplicate source basenames cannot collide. Original files are unchanged.
YOLO requires every selected episode to have a `train`, `val`, or `test` split;
no train/validation allocation is invented. Supply both train and validation data
before training with a consumer that requires both. COCO/CVAT standard files do
not carry split assignment; the native sidecar retains it.

Every export includes:

- The target labels (`annotations.json`, `annotations.xml`, or `data.yaml` and
  `labels/`), plus `images/`.
- `conversion-report.json`, identifying unsupported annotations and semantics
  that survive only in the native sidecar, and disclosing image conversion.
- `project.json`, a portable native sidecar with the complete selected annotation
  graph, image split assignments, object identities, and media paths.

Export defaults to rejecting unsupported kinds and semantic loss. For example,
YOLO detection cannot consume a caption or polygon. Uncertain, negative, and
outside annotations are not silently exported as positive training labels.
Object relationships, nested parents, text, and custom attributes also require
acknowledgement because standard consumers do not recover them from the sidecar.

```python
project.export_images(
    "/data/detection-output", format="yolo", task="detect",
    episode_ids=episodes, allow_lossy=True,
)
```

Inspect the conversion report before training. `allow_lossy=True` authorizes the
listed omissions in the target format; it does not delete native annotations.
Reimporting target labels reads only that format. To recover the entire selected
native project instead, use:

```python
from prism_eda.annotations.exchange import import_native
restored = import_native("/data/detection-output", "/data/restored-project")
```

## Format references

Mappings follow the primary format documentation:
[COCO](https://cocodataset.org/#format-data),
[Ultralytics detection](https://docs.ultralytics.com/datasets/detect/),
[Ultralytics segmentation](https://docs.ultralytics.com/datasets/segment/), and
[CVAT for images 1.1](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/).
Tests cover external fixtures, coordinate round trips, portable sidecars, failed
import rollback, explicit loss, unsafe paths, EXIF ambiguity, and XML rejection.
This is not certification against every downstream trainer or CVAT server version.
