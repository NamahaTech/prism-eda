# Robotics image and video annotation

`prism_eda.annotations` is an experimental, local annotation engine and browser
editor. It stores editable annotations separately from original media. It does
not upload data, load remote JavaScript, call a model provider, or require a GPU.
The existing EDA APIs and their no-write behavior are unchanged.

This is the first implementation, not a claim of production qualification on
hundreds of hours. The native project schema is version 1. Unsupported schema
versions are rejected rather than silently interpreted.

## Start on a Mac

Install the package from this checkout while this feature is unreleased:

```bash
python -m pip install -e .
brew install ffmpeg
python -m prism_eda.annotations /path/to/my-project --create
```

FFmpeg/ffprobe is needed for video inspection, sampled image statistics,
sub-episode generation, and the demo. Existing LeRobot metadata can be imported
without decoding video. Image editing uses Pillow. The UI is packaged with the
wheel; Node.js, Docker, a database service, and a GPU are not required.

The command opens a loopback-only browser editor and stays running until Ctrl+C.
Reopen the project later with the same command without `--create`.
An existing project is never overwritten by `--create`.

### Try the generated demonstration

```bash
python -m prism_eda.annotations /tmp/my-annotation-demo --demo
# Reopen the generated project later:
python -m prism_eda.annotations /tmp/my-annotation-demo/project
```

This generates a six-second, two-camera illustration with mock state/action
vectors, a cup track, and nested activity labels. It is explicitly synthetic
test data, not a robot demonstration suitable for training a useful policy.

For real data, begin with NVIDIA's
[cube-to-bowl example](https://github.com/NVIDIA/Isaac-GR00T/tree/main/demo_data/cube_to_bowl_5).
Download the metadata, Parquet, and camera files together. An MP4 alone does not
contain the robot's control commands. Official
[LeRobot PushT](https://huggingface.co/datasets/lerobot/pusht) is another small
integration dataset; [DROID](https://droid-dataset.github.io/) provides broader
real-world manipulation data for later evaluation. Pin the downloaded dataset
revision; repository layouts can change.

## Editor workflow

1. Open an image/video by absolute local path, or import a local LeRobot folder.
   Mounted NAS paths work for media. Keep the editable project database on local
   disk; network-filesystem SQLite locking is not supported.
2. Set the episode instruction, split, and outcome in **Episode settings**.
3. Add cameras if needed. **Sync** sets the source-to-episode clock mapping.
4. Create a task span, then assign smaller activity spans to that parent.
5. Define persistent object identities and reuse them across views/keyframes.
6. Choose a spatial tool and draw, or enter times and language annotations.
7. **Save annotation** commits one transaction. Undo/redo survives reopening the
   project. Unsaved drawing/form drafts are not crash-recovered.
8. Download a quality report and explicitly export a new dataset directory.

Supported manual primitives: classification, boxes, rotated boxes, polygons,
brush masks, keypoints/skeletons, captions, OCR regions/transcriptions, temporal
activities, events, and Q&A. OCR is manual transcription; no recognizer runs.
For keypoints, add points then enter zero-based skeleton `edges` in the geometry
inspector. Existing geometry can be replaced by drawing or edited numerically;
drag handles for individual vertices are not implemented.

Structured activities have a label/verb, actor identity, target identity, parent,
and optional description. Concurrent activities may overlap; a child's interval
must fit within its parent. Q&A has a question and answer grounded in an interval.

Spatial annotations on video are timestamped keyframes. The editor shows recorded
keyframes near their timestamps, not inferred masks on intervening frames.
Mark an object outside the view to record a visibility boundary. Linear box
interpolation is available explicitly in Python through `box_at`; it returns a
derived value and source IDs without saving it. Automatic mask propagation,
tracking models, captions, and other AI assistance are deferred.

Browser playback follows presentation time. Frame-step buttons use the nominal
FPS hint and are not an exact frame-index API for variable-rate video. Secondary
cameras are synchronized preview views, not hardware-synchronized displays.
Browser codec support varies; H.264 MP4 is a useful playback format. A playback
conversion must preserve timing, orientation, and coordinate mapping.

## Python API

```python
from prism_eda.annotations import AnnotationProject, Annotation

project = AnnotationProject.create("/data/annotation-project")
episode_ids = project.import_lerobot("/data/recorded-demo", episodes=[0, 1])
episode_id = episode_ids[0]

task = Annotation(
    episode_id=episode_id, kind="task", start=0.0, end=5.0,
    label="Place the cup on the tray",
)
project.put(task)
cup = project.add_object(episode_id, "Cup", category="cup")
project.put(Annotation(
    episode_id=episode_id, kind="segment", start=1.0, end=2.0,
    label="grasp", parent_id=task.id, object_id=cup.id,
    attributes={"target_id": cup.id},
))

editor = project.serve()  # notebook: keep the kernel running
# editor.close()
```

`put`, `edit`, `delete`, `undo`, and `redo` accept `expected_revision=` to reject
stale writes. The browser always supplies its last observed revision. Deleting
a referenced object, stream, or parent fails; use `edit(..., delete=...)` for an
explicit, atomic batch that removes or updates its dependents too.

Create ordinary image/video projects with `add_episode` and `add_media`:

```python
episode = project.add_episode("Inspection photo", duration=0)
image = project.add_media(episode.id, "/data/photo.jpg")
project.put(Annotation(
    episode.id, "box", start=0, end=0, stream_id=image.id,
    label="cup", geometry={"x": 10, "y": 20, "width": 80, "height": 90},
))
```

Image coordinates refer to the displayed image after EXIF orientation, not the
raw encoded pixel arrangement. Width/height and geometry must agree. Boxes use
top-left x/y and width/height in pixels. Rotated boxes additionally specify
degrees about the box center. Polygon/keypoint arrays contain pixel coordinates.
Masks use alternating background/foreground run lengths, start with background,
and explicitly declare `order="C"` and `size=[height,width]`. This is row-major
native RLE, **not** COCO's column-major RLE.

Times use episode-relative seconds. Activity intervals are `[start,end)`;
events/keyframes have equal start and end. For every stream:

```text
episode_time = source_time * clock_scale + offset
```

The library never guesses camera synchronization. Clock-scale changes are
represented but training exports reject them until an explicit resampling policy
is supplied. Robot units, coordinate frames, and action conventions must not be
inferred from column position or shape.

### Attach your own recorded telemetry

`attach_telemetry` accepts a local Parquet file with `timestamp`, `frame_index`,
`episode_index`, `observation.state`, and `action` columns. The last two are
fixed-width numeric lists. The frame index starts at zero, timestamps follow the
declared FPS, and the episode duration equals row count divided by FPS.

```python
from prism_eda.annotations import attach_telemetry

attach_telemetry(
    project, episode_id, "/data/robot.parquet", fps=30,
    robot_type="my_robot", state_names=["joint1", "gripper"],
    action_names=["joint1", "gripper"],
    units={"joint1": "radians", "gripper": "normalized_opening"},
    action_representation="absolute", coordinate_frame="robot_base",
)
```

Add the episode's video streams first, with unique camera names. The Parquet file
is referenced without rewriting it. Training export verifies values and alignment
before producing output. Force/tactile channels can be retained in an imported
recording; dedicated depth/audio/sensor annotation interfaces are not implemented.

## Persistence and portability

SQLite WAL transactions store the annotation graph and operation journal, with
full synchronous commits. A batch is entirely applied or rolled back. Undo then
editing discards the abandoned redo branch. Original media remains read-only.
This is one local editing session, not a collaboration service.

```python
project.export("/data/native-export", copy_media=True)
from prism_eda.annotations.exchange import import_native
restored = import_native("/data/native-export", "/data/restored-project")
```

Native export contains versioned JSON and optional media copies. It preserves
current annotations, not the original editing journal. With `copy_media=False`,
references remain absolute and require access to the original files. An import
of a portable project rejects paths escaping its bundle root.

## Training exports

Supported local imports: LeRobot v2.0, v2.1, v3.0. Exports: v2.1 and v3.0.
All selected episodes must share FPS, feature schema, and robot embodiment.
Only whole episodes export through this method. Existing destinations are never
overwritten; output is staged and published only after successful completion.

```python
project.export_lerobot(
    "/data/training-export", version="v3.0", language="deepest",
)
```

- `language="episode"`: use the episode instruction at every step.
- `language="deepest"`: use the deepest certain task/activity active at each
  step, falling back to the episode instruction. Ambiguous simultaneous labels at
  the same depth cause an error rather than an arbitrary choice.
- Recorded state/action values are preserved. Indices and language references
  are rebuilt for the export. Missing actions, nonfinite control values, changed
  clocks, irregular time grids, and missing camera mappings are rejected.
- Split assignments are retained. Export each split separately if episodes are
  not contiguous in the export order. `unassigned` stays explicitly unassigned.
- Numeric normalization statistics are exact for exported rows. RGB statistics
  are estimates from eight uniformly selected presentation times per episode,
  resized to 32×32; `export-report.json` discloses this. Set
  `image_statistics=False` to omit them and compute them in the training pipeline.
- Geometry, Q&A, events, hierarchy, certainty, and provenance live in
  `annotations.json`; a standard policy trainer does not automatically use them.
- v3 can preserve shared video shards and their offsets without re-encoding.
  Such shards may contain footage from other episodes. Use explicit sub-episode
  derivation when the exported files must contain only selected footage.

GR00T uses a separate v2.1 export with an explicit modality mapping:

```python
import json
modality = json.load(open("/data/recorded-demo/meta/modality.json"))
project.export_lerobot("/data/gr00t-export", version="v2.1", modality=modality)
```

The adapter validates state/action slice coverage, camera mapping, and the
supported task-index language mapping. It cannot validate whether declared
dimensions really represent the physical quantities their names claim. The
browser's GR00T option reuses matching source modality metadata. v2.1 requires
per-episode video files; shared v3 shards must first be derived into explicit
episodes. GR00T policy training remains an external integration, not a bundled
GPU training framework.

### Verify a real training consumer

The repository includes `scripts/verify_annotation_lerobot.py`, tested with
**LeRobot 0.4.2**, PyAV, and a two-camera synthetic export. It loads decoded RGB,
state, eight-step action windows, language, and normalization statistics through
the actual upstream loader and batches them with PyTorch. Run it in a separate
environment so LeRobot's training dependencies do not affect the EDA install:

```bash
HF_HUB_OFFLINE=1 python scripts/verify_annotation_lerobot.py /data/training-export
```

This is a loader/batching check, not a successful VLA fine-tuning run or evidence
of policy performance. Real-data evaluation and GPU training remain necessary.

### Explicit sub-episodes

```python
from prism_eda.annotations import derive_subepisode
clip = derive_subepisode(project, episode_id, "/data/grasp-project", start=1, end=3)
clip.export_lerobot("/data/grasp-training")
```

Boundaries must align to the recorded control grid. Videos are explicitly
re-encoded, timestamps rebased, intersecting spans clipped, and outside
keyframes excluded. Controls are sliced without changing values. Terminal flags
retain their recorded meaning; a new end boundary is a truncation, not invented
success. Source episode/time/revision provenance remains in metadata.

## Reports and current limits

`project.profile()` returns an ordinary `AnalysisResult`. It reports exact
activity coverage (union of intervals), annotation and label counts, uncertainty,
missing referenced media, and repeated media references crossing split boundaries.
JSON/HTML exports preserve evidence lineage and the existing branding switch.
Coverage does not prove semantic correctness; incomplete annotation is not
automatically a defect. Shared references are checked, not visual duplicates
across differently encoded videos.

The engine references media lazily and bounds telemetry preview windows (120s,
10,000 rows read, at most 500 plotted). Training export loads at most 250,000
rows per episode by default. Annotation graphs and masks are currently materialized
per episode for editing and across the project for native export/reporting; huge
mask-heavy projects need further benchmarking and storage work. This release
does not certify hundred-hour performance.

Not implemented: AI assistance, collaboration/review queues, exact VFR frame-index
editing, mask propagation, ontology administration, advanced format adapters,
ROS/MCAP ingestion, depth/audio editing, and production-scale performance validation.
These limits are deliberate scope records, not implied support through arbitrary
metadata fields.

## Image format interoperability

COCO, YOLO, and CVAT image adapters now support explicit import/export for boxes
and polygons, masks and skeletons, plus rotated boxes and tags in CVAT.
CVAT video tracks use actual frame timestamps; YOLO pose is supported. Imports are atomic; exports
include portable native sidecars and conversion reports. See the
[format guide](annotation-formats.md) for the exact support matrix and examples.
