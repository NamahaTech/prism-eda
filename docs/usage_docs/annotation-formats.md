# COCO, YOLO and CVAT interchange

This experimental source-checkout feature bridges the local annotation engine to
common image datasets and CVAT video tracks. It does not require a GPU or contact a hosted labeling
service. Use `AnnotationProject.import_images()` / `export_images()` or the
**COCO / YOLO / CVAT** import button and image export choices in the local editor.

## Supported formats

| Format | Import and export | Not supported by this adapter |
| --- | --- | --- |
| COCO instances/keypoints JSON | Boxes, single polygons, RLE masks, crowd flags, named skeletons | Multipart polygon lists, captions, panoptic data |
| Ultralytics YOLO detection | Normalized class / center / width / height labels | Oriented boxes, classification directory layouts |
| Ultralytics YOLO segmentation | Normalized polygon vertices | Brush masks, holes, multipart instances |
| Ultralytics YOLO pose | Named keypoints, visibility, instance box | Raster masks; standard topology field |
| CVAT for images 1.1 XML | Boxes, rotated boxes, polygons, image tags, masks, skeletons | Standalone points, polylines, ellipses, cuboids |
| CVAT for video 1.1 XML | Persistent object tracks, boxes, rotated boxes, polygons, masks, skeletons, outside/keyframe flags | Filtered/trimmed tasks, inferred frame remapping |

Image adapters never extract video frames, interpolate tracks,
convert a mask into a polygon, or invent a robot action. Select image episodes
explicitly when a project also contains video or telemetry. The native project
and LeRobot adapters remain the path for recorded robot controls.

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


## Masks and skeletons

COCO imports compressed ASCII and uncompressed column-major RLE; exports use
uncompressed column-major RLE. CVAT uses cropped row-major RLE. Conversion retains
holes and disconnected foreground regions exactly; no polygon approximation is
performed. Masks are limited to 16,777,216 pixels per instance. Empty foreground,
invalid run lengths, mismatched dimensions and out-of-plane crops are rejected.
Multipart COCO polygon lists still require explicit conversion to RLE upstream.
YOLO segmentation remains polygon-only.

Native keypoints may include `names`, zero-based `edges`, an explicit `bbox`
(`[x, y, width, height]`), and visibility 0/1/2 (absent/occluded/visible). COCO edges
are converted to/from one-based indices. A combined COCO pose and segmentation
is retained in `geometry.instance_geometry`. CVAT uses labeled SVG skeleton
metadata and named child points. Invisible points are hidden in the editor.

Use `task="pose"` with both YOLO image methods. All classes must have the same
point count. Exports write `kpt_shape`, `kpt_names`, and optional `flip_idx` when
explicitly supplied. Topology travels in the `prism_skeletons` YAML extension;
standard YOLO trainers do not consume that extension. Without an explicit box,
pose export derives the bounding box of non-absent points; a degenerate box fails.
CVAT cannot carry the pose instance box/mask, and COCO cannot carry `flip_idx`;
these require `allow_lossy=True` and remain in the native sidecar.

## CVAT video tracks

```python
episodes = project.import_cvat_video(
    "/data/tracks.xml", video_path="/data/camera.mp4", split="train",
    offset=0, clock_scale=1,
)
stream = next(s for s in project.records("stream")
              if s["episode_id"] == episodes[0])
project.export_cvat_video(
    "/data/cvat-export", stream_id=stream["id"], copy_media=True,
)
```

Select **CVAT video tracks** in the browser import/export dialog. Import needs
an explicit local video; export uses the currently selected camera. FFprobe
indexes actual presentation timestamps, including variable frame rate, with a
120-second limit and at most 250,000 video packets/frames. Larger recordings
must be split explicitly. Frames are normalized to the first presentation time
and mapped through stream offset/clock scale. Export requires each annotation to
land within one microsecond of a real frame; no FPS rounding is performed.

One external track maps to one persistent object; outside, occlusion, keyframe,
and per-node visibility are preserved. Custom CVAT attribute values survive as
text; original attribute editor types/constraints are not reconstructed. Sparse
tracks stay sparse. CVAT may interpolate or extend tracks between/after samples;
its playback is not a claim that Prism generated those missing frames.

Exports write `annotations.xml`, `frame-times.json`, `conversion-report.json`,
and a native sidecar for the entire selected episode. By default media stays at
its original local paths; `copy_media=True` copies all episode streams for a
portable native project. Other cameras, captions, hierarchical semantics and
robot controls are outside CVAT's track format: unsupported labels/semantics
require explicit lossy export and are retained in that sidecar. Filtered tasks,
nonzero start frames, mixed shape kinds within a track, duplicate frames and
out-of-range indices fail before the import commits.

Format references: [COCO mask API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/mask.py),
[Ultralytics pose](https://docs.ultralytics.com/datasets/pose/), and
[CVAT XML 1.1](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/).
