"use strict";
const $ = (id) => document.getElementById(id);
const token =
  new URLSearchParams(location.hash.slice(1)).get("token") ||
  sessionStorage.getItem("annotation-token") ||
  "";
sessionStorage.setItem("annotation-token", token);
history.replaceState(null, "", location.pathname);
const spatial = new Set([
  "box",
  "rotated_box",
  "polygon",
  "mask",
  "keypoints",
  "ocr",
]);
let episodes = [],
  records = [],
  revision = 0,
  episode = null,
  camera = null,
  selected = null;
let time = 0,
  geometry = {},
  points = [],
  down = null,
  draft = false,
  busy = false;
const mask = document.createElement("canvas"),
  maskContext = mask.getContext("2d");
const canvas = $("overlay"),
  context = canvas.getContext("2d");
let telemetryRows = [],
  telemetryTimeColumn = "timestamp";

function notice(message, error = false) {
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
}
async function api(path, body) {
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: {
      "X-Annotation-Token": token,
      ...(body ? { "Content-Type": "application/json" } : {}),
    },
    body: body ? JSON.stringify({ ...body, revision }) : undefined,
  });
  const result = await response.json();
  if (!response.ok)
    throw new Error(result.error || `Request failed (${response.status})`);
  if (result.revision !== undefined) {
    revision = result.revision;
    $("revision").textContent =
      `Project revision ${revision} · edits saved locally`;
  }
  return result;
}
function run(fn) {
  return async (...args) => {
    args[0]?.preventDefault?.();
    if (busy) return;
    busy = true;
    try {
      await fn(...args);
    } catch (error) {
      notice(error.message, true);
    } finally {
      busy = false;
    }
  };
}
function element(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
}
function options(select, items, blank) {
  const previous = select.value;
  select.replaceChildren();
  if (blank !== undefined) select.add(new Option(blank, ""));
  for (const item of items)
    select.add(new Option(item.name || item.label || item.id, item.id));
  select.value = previous;
}
function annotations() {
  return records.filter((r) => r.type === "annotation");
}
function objects() {
  return records.filter((r) => r.type === "object");
}
function cameras() {
  return records.filter(
    (r) => r.type === "stream" && ["video", "image"].includes(r.kind),
  );
}
function mediaURL(stream) {
  return `/media/${encodeURIComponent(stream.id)}?token=${encodeURIComponent(token)}`;
}
async function refreshLibrary(preferred) {
  const result = await api("/api/episodes");
  episodes = result.episodes;
  renderLibrary();
  const id = preferred || episode?.id || episodes[0]?.id;
  if (id && episodes.some((e) => e.id === id)) await loadEpisode(id);
  else {
    episode = null;
    $("editor").hidden = true;
    $("empty").hidden = false;
  }
}
function renderLibrary() {
  $("episode-count").textContent = episodes.length;
  $("episodes").replaceChildren();
  const query = $("search").value.toLowerCase();
  for (const e of episodes.filter((e) =>
    e.name.toLowerCase().includes(query),
  )) {
    const button = element(
      "button",
      undefined,
      `episode${e.id === episode?.id ? " active" : ""}`,
    );
    button.append(
      element("b", e.name),
      element("small", `${e.duration.toFixed(1)}s · ${e.split} · ${e.outcome}`),
    );
    button.onclick = run(() => loadEpisode(e.id));
    $("episodes").append(button);
  }
}
async function loadEpisode(id, preserve = false) {
  const snapshot = await api(`/api/snapshot?episode=${encodeURIComponent(id)}`);
  records = snapshot.records;
  episode = records.find((r) => r.type === "episode");
  if (!episode) throw new Error("Episode no longer exists");
  $("episode-title").textContent = episode.name;
  $("empty").hidden = true;
  $("editor").hidden = false;
  $("seek").max = episode.duration;
  renderLibrary();
  const oldCamera = camera?.id;
  options($("camera"), cameras());
  $("camera").value = cameras().some((s) => s.id === oldCamera)
    ? oldCamera
    : cameras()[0]?.id || "";
  const nextCamera = cameras().find((s) => s.id === $("camera").value);
  if (!preserve || camera?.id !== nextCamera?.id) showCamera(nextCamera);
  else camera = nextCamera;
  updateChoices();
  renderTimeline();
  if (preserve && selected) selectAnnotation(selected.id);
  else resetForm();
}
function updateChoices() {
  options(
    $("parent"),
    annotations()
      .filter(
        (a) => ["task", "segment"].includes(a.kind) && a.id !== selected?.id,
      )
      .map((a) => ({ ...a, name: a.label || a.text || a.kind })),
    "No parent",
  );
  for (const id of ["object", "actor", "target"])
    options($(id), objects(), id === "object" ? "No object" : "Unspecified");
}
function showCamera(stream) {
  $("video").pause();
  camera = stream;
  $("other-cameras").replaceChildren();
  if (!camera) {
    $("stage").hidden = true;
    return;
  }
  $("stage").hidden = false;
  canvas.width = mask.width = camera.width;
  canvas.height = mask.height = camera.height;
  const isVideo = camera.kind === "video";
  $("video").hidden = !isVideo;
  $("image").hidden = isVideo;
  if (isVideo) {
    $("video").src = mediaURL(camera);
    $("video").onloadedmetadata = () =>
      setTime(Math.min(time, episode.duration));
  } else {
    $("video").removeAttribute("src");
    $("image").src = mediaURL(camera);
    $("image").onload = draw;
  }
  $("dimensions").textContent =
    `${camera.width} × ${camera.height} · display pixels`;
  for (const other of cameras().filter(
    (s) => s.id !== camera.id && s.kind === "video",
  )) {
    const card = element("div", undefined, "camera-preview"),
      video = element("video");
    video.muted = true;
    video.preload = "metadata";
    video.src = mediaURL(other);
    video.dataset.stream = other.id;
    video.onloadedmetadata = () => syncOther();
    card.append(video, element("small", other.name));
    $("other-cameras").append(card);
  }
  setTime(Math.min(time, episode.duration));
}
function sourceTime(s, t) {
  return (t - s.offset) / s.clock_scale;
}
function syncOther() {
  for (const v of $("other-cameras").querySelectorAll("video")) {
    const s = cameras().find((s) => s.id === v.dataset.stream),
      t = sourceTime(s, time);
    if (Number.isFinite(v.duration)) {
      v.style.opacity = t < 0 || t > v.duration ? "0.2" : "1";
      if (Math.abs(v.currentTime - t) > 0.15)
        v.currentTime = Math.max(0, Math.min(t, v.duration));
    }
  }
}
function setTime(value, seek = true) {
  time = Math.max(0, Math.min(episode?.duration || 0, Number(value) || 0));
  $("seek").value = time;
  $("clock").textContent =
    `${time.toFixed(3)} / ${(episode?.duration || 0).toFixed(3)}`;
  if (
    camera?.kind === "video" &&
    seek &&
    Number.isFinite($("video").duration)
  ) {
    const t = sourceTime(camera, time);
    $("video").currentTime = Math.max(0, Math.min(t, $("video").duration));
    $("stage").style.opacity = t < 0 || t > $("video").duration ? "0.3" : "1";
  }
  syncOther();
  draw();
}
$("video").ontimeupdate = () => {
  if (camera) {
    const value = $("video").currentTime * camera.clock_scale + camera.offset;
    if (value >= episode.duration) $("video").pause();
    setTime(value, false);
  }
};
$("video").onerror = () =>
  notice(
    "This browser cannot play the recording. Convert a copy to H.264 MP4 while preserving timestamps, then relink it.",
    true,
  );
$("video").onplay = () => ($("play").textContent = "Ⅱ");
$("video").onpause = () => ($("play").textContent = "▶");
$("play").onclick = run(async () => {
  if (camera?.kind !== "video") return;
  if ($("video").paused) await $("video").play();
  else $("video").pause();
});
$("seek").oninput = () => {
  $("video").pause();
  setTime($("seek").value);
};
$("back").onclick = () => setTime(time - 1 / (camera?.metadata.fps_hint || 30));
$("forward").onclick = () =>
  setTime(time + 1 / (camera?.metadata.fps_hint || 30));
$("speed").onchange = () =>
  ($("video").playbackRate = Number($("speed").value));
$("camera").onchange = () => {
  showCamera(cameras().find((s) => s.id === $("camera").value));
  resetForm();
};
$("search").oninput = renderLibrary;

function depthOf(a) {
  let d = 0,
    p = a.parent_id;
  const seen = new Set();
  while (p && !seen.has(p)) {
    seen.add(p);
    d++;
    p = annotations().find((x) => x.id === p)?.parent_id;
  }
  return d;
}
function renderTimeline() {
  $("timeline").replaceChildren();
  for (const a of annotations().sort(
    (a, b) =>
      a.start - b.start || depthOf(a) - depthOf(b) || a.id.localeCompare(b.id),
  )) {
    const row = element(
      "div",
      undefined,
      `timeline-row${selected?.id === a.id ? " selected" : ""}`,
    );
    row.tabIndex = 0;
    row.role = "button";
    const name = element("div", a.label || a.text || a.kind, "timeline-name");
    name.style.paddingLeft = `${Math.min(depthOf(a), 5) * 9}px`;
    name.append(
      element(
        "small",
        `${a.kind} · ${a.start.toFixed(2)}–${a.end.toFixed(2)}s`,
      ),
    );
    const lane = element("div", undefined, "lane"),
      span = element(
        "div",
        undefined,
        `span ${a.start === a.end ? "event" : ""} ${a.status}`,
      );
    span.style.left = `${episode.duration ? (a.start / episode.duration) * 100 : 0}%`;
    span.style.width = `${episode.duration ? ((a.end - a.start) / episode.duration) * 100 : 100}%`;
    lane.append(span);
    row.append(name, lane);
    row.onclick = () => {
      selectAnnotation(a.id);
      setTime(a.start);
    };
    row.onkeydown = (e) => {
      if (e.key === "Enter") row.click();
    };
    $("timeline").append(row);
  }
  if (!annotations().length)
    $("timeline").append(
      element(
        "p",
        "No annotations yet. Mark a span or draw your first object.",
        "hint",
      ),
    );
}
function resetForm() {
  selected = null;
  geometry = {};
  points = [];
  draft = false;
  maskContext.clearRect(0, 0, mask.width, mask.height);
  $("annotation-form").reset();
  $("start").value = time.toFixed(3);
  $("end").value = time.toFixed(3);
  $("edit-state").textContent = "NEW";
  $("delete").hidden = true;
  updateChoices();
  kindChanged();
  renderTimeline();
}
function selectAnnotation(id) {
  const a = annotations().find((a) => a.id === id);
  if (!a) {
    resetForm();
    return;
  }
  selected = a;
  geometry = structuredClone(a.geometry);
  points = geometry.points || [];
  draft = true;
  if (a.stream_id && a.stream_id !== camera?.id) {
    $("camera").value = a.stream_id;
    showCamera(cameras().find((s) => s.id === a.stream_id));
  }
  updateChoices();
  for (const key of ["kind", "start", "end", "label", "text", "status"])
    $(key).value = a[key];
  $("parent").value = a.parent_id || "";
  $("object").value = a.object_id || "";
  $("actor").value = a.attributes.actor_id || "";
  $("target").value = a.attributes.target_id || "";
  $("outside").checked = !!a.attributes.outside;
  $("question").value = a.attributes.question || "";
  $("angle").value = geometry.angle || 0;
  $("geometry").value = JSON.stringify(geometry);
  $("edit-state").textContent = "EDITING";
  $("delete").hidden = false;
  maskContext.clearRect(0, 0, mask.width, mask.height);
  if (a.kind === "mask") loadMask(geometry);
  kindChanged(false);
  renderTimeline();
  draw();
}
function kindChanged(clear = true) {
  const kind = $("kind").value;
  $("spatial-controls").hidden = !spatial.has(kind);
  $("question-label").hidden = kind !== "qa";
  $("draw-help").textContent =
    kind === "polygon" || kind === "keypoints"
      ? "Click to add points. Enter or Finish completes the shape."
      : kind === "mask"
        ? "Paint a mask. Enable Erase to remove pixels, then Finish."
        : "Drag to draw a rectangle. Adjust angle for a rotated box.";
  if (clear) {
    geometry = {};
    points = [];
    draft = false;
    $("geometry").value = "";
    maskContext.clearRect(0, 0, mask.width, mask.height);
  }
  if (spatial.has(kind) || kind === "event") {
    $("end").value = $("start").value;
    $("end").disabled = true;
  } else $("end").disabled = false;
  draw();
}
$("kind").onchange = () => kindChanged();
$("new").onclick = resetForm;
$("start").oninput = () => {
  if ($("end").disabled) $("end").value = $("start").value;
};
$("mark-start").onclick = () => {
  $("start").value = time.toFixed(3);
  $("start").oninput();
};
$("mark-end").onclick = () => {
  if (!$("end").disabled) $("end").value = time.toFixed(3);
};
$("angle").oninput = () => {
  if (geometry.width) {
    geometry.angle = Number($("angle").value);
    $("geometry").value = JSON.stringify(geometry);
    draw();
  }
};
$("geometry").onchange = () => {
  try {
    geometry = JSON.parse($("geometry").value || "{}");
    draft = true;
    if ($("kind").value === "mask") loadMask(geometry);
    draw();
  } catch (e) {
    notice(e.message, true);
  }
};

function coordinates(e) {
  const rect = canvas.getBoundingClientRect();
  return [
    Math.max(
      0,
      Math.min(
        canvas.width,
        ((e.clientX - rect.left) * canvas.width) / rect.width,
      ),
    ),
    Math.max(
      0,
      Math.min(
        canvas.height,
        ((e.clientY - rect.top) * canvas.height) / rect.height,
      ),
    ),
  ];
}
function paint(point) {
  maskContext.globalCompositeOperation = $("erase").checked
    ? "destination-out"
    : "source-over";
  maskContext.fillStyle = "#9ee6c3";
  maskContext.beginPath();
  maskContext.arc(...point, Number($("brush").value) / 2, 0, Math.PI * 2);
  maskContext.fill();
}
canvas.onpointerdown = (e) => {
  if (!camera || !spatial.has($("kind").value)) return;
  $("video").pause();
  canvas.setPointerCapture(e.pointerId);
  down = coordinates(e);
  draft = true;
  $("start").value = $("end").value = time.toFixed(3);
  if (["polygon", "keypoints"].includes($("kind").value)) {
    points.push(down);
    geometry = {
      points,
      ...($("kind").value === "keypoints" ? { edges: [] } : {}),
    };
  } else if ($("kind").value === "mask") paint(down);
  else geometry = { x: down[0], y: down[1], width: 0, height: 0 };
  draw();
};
canvas.onpointermove = (e) => {
  if (!down) return;
  const p = coordinates(e),
    kind = $("kind").value;
  if (kind === "mask") {
    const distance = Math.hypot(p[0] - down[0], p[1] - down[1]),
      steps = Math.max(
        1,
        Math.ceil(distance / Math.max(1, Number($("brush").value) / 3)),
      );
    for (let i = 1; i <= steps; i++)
      paint([
        down[0] + ((p[0] - down[0]) * i) / steps,
        down[1] + ((p[1] - down[1]) * i) / steps,
      ]);
    down = p;
  } else if (!["polygon", "keypoints"].includes(kind))
    geometry = {
      x: Math.min(down[0], p[0]),
      y: Math.min(down[1], p[1]),
      width: Math.abs(p[0] - down[0]),
      height: Math.abs(p[1] - down[1]),
      ...(kind === "rotated_box" ? { angle: Number($("angle").value) } : {}),
    };
  draw();
};
canvas.onpointerup = () => {
  down = null;
  if ($("kind").value !== "mask")
    $("geometry").value = JSON.stringify(geometry);
};
canvas.onpointercancel = () => (down = null);
function maskGeometry() {
  const pixels = maskContext.getImageData(0, 0, mask.width, mask.height).data;
  const counts = [];
  let current = 0,
    count = 0;
  for (let i = 3; i < pixels.length; i += 4) {
    const bit = pixels[i] > 127 ? 1 : 0;
    if (bit !== current) {
      counts.push(count);
      count = 0;
      current = bit;
    }
    count++;
  }
  counts.push(count);
  return { size: [mask.height, mask.width], order: "C", counts };
}
function loadMask(g) {
  if (!g.counts || g.size?.[0] !== mask.height || g.size?.[1] !== mask.width)
    return;
  const data = maskContext.createImageData(mask.width, mask.height);
  let offset = 0,
    bit = 0;
  for (const count of g.counts) {
    for (
      let i = 0;
      i < count && offset < mask.width * mask.height;
      i++, offset++
    )
      if (bit) {
        const p = offset * 4;
        data.data[p] = 158;
        data.data[p + 1] = 230;
        data.data[p + 2] = 195;
        data.data[p + 3] = 255;
      }
    bit = 1 - bit;
  }
  maskContext.putImageData(data, 0, 0);
}
$("finish").onclick = () => {
  if ($("kind").value === "mask") geometry = maskGeometry();
  else if (["polygon", "keypoints"].includes($("kind").value))
    geometry = { ...geometry, points };
  $("geometry").value = JSON.stringify(geometry);
  notice("Shape ready. Save annotation to commit.");
  draw();
};
function drawShape(g, kind, color, label = "") {
  context.save();
  context.strokeStyle = color;
  context.fillStyle = color;
  context.lineWidth = Math.max(1.5, canvas.width / 500);
  context.font = `${Math.max(12, canvas.width / 60)}px sans-serif`;
  if (["box", "ocr", "rotated_box"].includes(kind) && g.width) {
    context.translate(g.x + g.width / 2, g.y + g.height / 2);
    context.rotate(((g.angle || 0) * Math.PI) / 180);
    context.strokeRect(-g.width / 2, -g.height / 2, g.width, g.height);
    if (label) context.fillText(label, -g.width / 2, -g.height / 2 - 5);
  } else if (g.points?.length) {
    context.beginPath();
    g.points.forEach((p, i) =>
      i ? context.lineTo(p[0], p[1]) : context.moveTo(p[0], p[1]),
    );
    if (kind === "polygon") {
      context.closePath();
      context.stroke();
      context.globalAlpha = 0.13;
      context.fill();
      context.globalAlpha = 1;
    } else {
      for (const [a, b] of g.edges || []) {
        if (
          g.points[a] &&
          g.points[b] &&
          g.points[a][2] !== 0 &&
          g.points[b][2] !== 0
        ) {
          context.beginPath();
          context.moveTo(...g.points[a].slice(0, 2));
          context.lineTo(...g.points[b].slice(0, 2));
          context.stroke();
        }
      }
    }
    for (const p of g.points) {
      if (kind === "keypoints" && p[2] === 0) continue;
      context.beginPath();
      context.arc(p[0], p[1], Math.max(3, canvas.width / 180), 0, Math.PI * 2);
      context.fill();
    }
  }
  context.restore();
}
function draw() {
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!camera) return;
  const epsilon = 0.5 / (camera.metadata.fps_hint || 30);
  for (const a of annotations().filter(
    (a) =>
      a.stream_id === camera.id &&
      a.id !== selected?.id &&
      !a.attributes.outside &&
      spatial.has(a.kind) &&
      (camera.kind === "image" || Math.abs(a.start - time) <= epsilon),
  )) {
    if (a.kind !== "mask") drawShape(a.geometry, a.kind, "#eec986", a.label);
    else {
      const temp = document.createElement("canvas");
      temp.width = mask.width;
      temp.height = mask.height;
      temp.getContext("2d").drawImage(mask, 0, 0);
      loadMask(a.geometry);
      context.globalAlpha = 0.4;
      context.drawImage(mask, 0, 0);
      context.globalAlpha = 1;
      maskContext.clearRect(0, 0, mask.width, mask.height);
      maskContext.drawImage(temp, 0, 0);
    }
  }
  if (
    draft &&
    spatial.has($("kind").value) &&
    (camera.kind === "image" ||
      Math.abs(Number($("start").value) - time) <= epsilon)
  ) {
    if ($("kind").value === "mask") {
      context.globalAlpha = 0.5;
      context.drawImage(mask, 0, 0);
      context.globalAlpha = 1;
    } else drawShape(geometry, $("kind").value, "#9ee6c3", $("label").value);
  }
}
$("annotation-form").onsubmit = run(async (e) => {
  e.preventDefault();
  if (!episode) throw new Error("Open an episode first");
  const kind = $("kind").value;
  if (kind === "mask") geometry = maskGeometry();
  else if (spatial.has(kind))
    geometry = JSON.parse($("geometry").value || JSON.stringify(geometry));
  const attributes = { ...(selected?.attributes || {}) };
  for (const [key, id] of [
    ["actor_id", "actor"],
    ["target_id", "target"],
    ["question", "question"],
  ]) {
    delete attributes[key];
    if ($(id).value) attributes[key] = $(id).value;
  }
  if ($("label").value) attributes.verb = $("label").value;
  attributes.outside = $("outside").checked;
  const record = {
    type: "annotation",
    id: selected?.id || crypto.randomUUID(),
    episode_id: episode.id,
    kind,
    start: Number($("start").value),
    end: Number($("end").value),
    label: $("label").value,
    text: $("text").value,
    status: $("status").value,
    origin: "human",
    parent_id: $("parent").value || null,
    object_id: $("object").value || null,
    stream_id: spatial.has(kind) ? camera?.id : null,
    geometry: spatial.has(kind) ? geometry : {},
    attributes,
  };
  await api("/api/put", { record });
  selected = null;
  await loadEpisode(episode.id, true);
  notice("Annotation saved. Original media is unchanged.");
});
$("delete").onclick = run(async () => {
  if (selected) {
    await api("/api/delete", { id: selected.id });
    selected = null;
    await loadEpisode(episode.id, true);
    notice("Deleted. Undo is available.");
  }
});
$("undo").onclick = run(async () => {
  await api("/api/undo", {});
  await refreshLibrary();
  notice("Undo applied.");
});
$("redo").onclick = run(async () => {
  await api("/api/redo", {});
  await refreshLibrary();
  notice("Redo applied.");
});

let dialogAction = null;
function dialog(title, fields, note, action) {
  $("dialog-title").textContent = title;
  $("dialog-note").textContent = note;
  $("dialog-fields").replaceChildren();
  for (const field of fields) {
    const label = element("label", field.label);
    let input;
    if (field.options) {
      input = element("select");
      for (const [value, text] of field.options)
        input.add(new Option(text, value));
    } else input = element(field.multiline ? "textarea" : "input");
    input.name = field.name;
    input.value = field.value ?? field.options?.[0]?.[0] ?? "";
    input.required = !!field.required;
    if (field.placeholder) input.placeholder = field.placeholder;
    label.append(input);
    $("dialog-fields").append(label);
  }
  const format = $("dialog-fields").querySelector('[name="format"]');
  if (format) {
    const updateFields = () => {
      for (const field of fields) {
        if (!field.formats) continue;
        const input = $("dialog-fields").querySelector(
          `[name="${field.name}"]`,
        );
        input.parentElement.hidden = !field.formats.includes(format.value);
        input.disabled = input.parentElement.hidden;
      }
    };
    format.onchange = updateFields;
    updateFields();
  }
  dialogAction = action;
  $("dialog").showModal();
}
$("cancel-dialog").onclick = () => $("dialog").close();
$("dialog-form").onsubmit = run(async (e) => {
  e.preventDefault();
  const values = Object.fromEntries(new FormData(e.target));
  await dialogAction(values);
  $("dialog").close();
});
function mediaDialog(existing = false) {
  if (existing && !episode) return;
  dialog(
    existing ? "Add synchronized camera" : "Open local image or video",
    [
      {
        name: "path",
        label: "Absolute file path",
        placeholder: "/Volumes/recordings/demo.mp4",
        required: true,
      },
      { name: "name", label: existing ? "Camera name" : "Episode name" },
      ...(existing
        ? [
            {
              name: "offset",
              label: "Episode time at source time zero (seconds)",
              value: "0",
            },
          ]
        : []),
    ],
    "Media stays at its original path. Video inspection requires ffprobe on PATH.",
    async (values) => {
      const result = await api("/api/add-media", {
        ...values,
        ...(existing ? { episode_id: episode.id } : {}),
      });
      await refreshLibrary(result.episode_id);
      notice("Media opened. Ready to annotate.");
    },
  );
}
$("add-media").onclick = () => mediaDialog();
$("add-camera").onclick = () => mediaDialog(true);
$("import-lerobot").onclick = () =>
  dialog(
    "Import recorded demonstrations",
    [
      { name: "path", label: "Local LeRobot dataset folder", required: true },
      {
        name: "episodes",
        label: "Episode indices (optional)",
        placeholder: "0, 1, 2",
      },
    ],
    "Supports local v2.0, v2.1 and v3.0 datasets. Camera files and telemetry must already be downloaded.",
    async (values) => {
      const ids = values.episodes.trim()
        ? values.episodes.split(",").map((x) => Number(x.trim()))
        : null;
      await api("/api/import-lerobot", { path: values.path, episodes: ids });
      await refreshLibrary();
      notice("Dataset imported. Recorded states and actions remain intact.");
    },
  );
$("new-object").onclick = () => {
  if (!episode) return;
  dialog(
    "Define an object identity",
    [
      { name: "name", label: "Object name", required: true },
      {
        name: "category",
        label: "Category",
        placeholder: "cup / left gripper / tray",
      },
    ],
    "Reuse this identity across camera views and keyframes.",
    async (values) => {
      const id = crypto.randomUUID();
      await api("/api/put", {
        record: { type: "object", id, episode_id: episode.id, ...values },
      });
      const snapshot = await api(`/api/snapshot?episode=${episode.id}`);
      records = snapshot.records;
      updateChoices();
      $("object").value = id;
      notice("Object identity created.");
    },
  );
};
$("episode-settings").onclick = () => {
  if (!episode) return;
  dialog(
    "Episode settings",
    [
      { name: "name", label: "Name", value: episode.name, required: true },
      {
        name: "task",
        label: "Task instruction",
        value: episode.task,
        multiline: true,
      },
      {
        name: "split",
        label: "Dataset split",
        value: episode.split,
        options: ["unassigned", "train", "val", "test"].map((s) => [s, s]),
      },
      {
        name: "outcome",
        label: "Outcome",
        value: episode.outcome,
        options: ["unknown", "success", "failure", "uncertain"].map((s) => [
          s,
          s,
        ]),
      },
    ],
    "The task instruction is used for episode-level language training exports.",
    async (values) => {
      await api("/api/put", { record: { ...episode, ...values } });
      await refreshLibrary();
      notice("Episode settings saved.");
    },
  );
};
$("export").onclick = () =>
  dialog(
    "Export dataset",
    [
      { name: "path", label: "New destination directory", required: true },
      {
        name: "format",
        label: "Format",
        options: [
          ["native", "Native annotation project"],
          ["v3.0", "LeRobot v3.0"],
          ["v2.1", "LeRobot v2.1"],
          ["gr00t", "GR00T (source modality mapping)"],
          ["subepisode", "Derived sub-episode project"],
          ["coco", "COCO boxes / polygons / masks / skeletons"],
          ["yolo-detect", "YOLO image detection"],
          ["yolo-segment", "YOLO image segmentation polygons"],
          ["yolo-pose", "YOLO pose skeletons"],
          ["cvat", "CVAT for images 1.1"],
          ["cvat-video", "CVAT video tracks"],
        ],
      },
      {
        name: "image_scope",
        formats: ["coco", "cvat", "yolo-detect", "yolo-segment", "yolo-pose"],
        label: "Image export selection",
        options: [
          ["current", "Current image episode"],
          ["all", "All image episodes (image-only project)"],
        ],
      },
      {
        name: "allow_lossy",
        formats: [
          "coco",
          "cvat",
          "yolo-detect",
          "yolo-segment",
          "yolo-pose",
          "cvat-video",
        ],
        label: "Image format limitations",
        options: [
          ["false", "Stop if labels or semantics are unsupported"],
          ["true", "Allow omissions; retain all labels in native sidecar"],
        ],
      },
      {
        name: "language",
        formats: ["v3.0", "v2.1", "gr00t"],
        label: "Training instruction",
        options: [
          ["episode", "Episode task"],
          ["deepest", "Deepest certain task / subtask"],
        ],
      },
      {
        name: "start",
        label: "Sub-episode start (seconds)",
        value: "0",
        formats: ["subepisode"],
      },
      {
        name: "end",
        formats: ["subepisode"],
        label: "Sub-episode end (seconds)",
        value: String(episode?.duration || 0),
      },
      {
        name: "copy_media",
        formats: ["native", "cvat-video"],
        label: "Native export media",
        options: [
          ["false", "Reference originals"],
          ["true", "Copy media for portability"],
        ],
      },
    ],
    "Existing destinations are never overwritten. LeRobot/GR00T require recorded states/actions. Image exports include a conversion report and portable native sidecar. Standard trainers read only their supported labels.",
    async (values) => {
      notice("Exporting… this can take time for large recordings.");
      await api("/api/export", {
        ...values,
        episode_id: episode?.id,
        stream_id: camera?.id,
        copy_media: values.copy_media === "true",
        allow_lossy: values.allow_lossy === "true",
      });
      notice(`Export complete: ${values.path}`);
    },
  );
$("report").onclick = run(async () => {
  const response = await fetch("/api/report", {
    headers: { "X-Annotation-Token": token },
  });
  if (!response.ok) throw new Error("Report failed");
  const url = URL.createObjectURL(await response.blob());
  const link = element("a");
  link.href = url;
  link.download = "annotation-quality.html";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  notice("Quality report downloaded.");
});
$("load-telemetry").onclick = run(async () => {
  const stream = records.find(
    (r) => r.type === "stream" && r.kind === "telemetry",
  );
  if (!stream) throw new Error("No robot telemetry in this episode");
  const result = await api(
    `/api/telemetry?stream=${stream.id}&start=${Math.max(0, time - 5)}&end=${Math.min(episode.duration, time + 5)}`,
  );
  telemetryRows = result.rows;
  telemetryTimeColumn = stream.metadata.time_column || "timestamp";
  const keys = Object.keys(telemetryRows[0] || {}).filter(
    (k) =>
      Array.isArray(telemetryRows[0][k]) ||
      typeof telemetryRows[0][k] === "number",
  );
  options(
    $("telemetry-channel"),
    keys.map((k) => ({ id: k, name: k })),
  );
  $("telemetry-channel").value = keys.includes("observation.state")
    ? "observation.state"
    : keys[0] || "";
  $("telemetry-info").textContent =
    `${result.rows.length} displayed rows · stride ${result.stride}${result.truncated ? " · read capped at 10,000 rows" : ""}. Plot uses original source timestamps.`;
  plotTelemetry();
});
function plotTelemetry() {
  const c = $("telemetry-plot"),
    ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!telemetryRows.length) return;
  const key = $("telemetry-channel").value,
    values = telemetryRows.map((r) =>
      Array.isArray(r[key]) ? r[key] : [r[key]],
    ),
    flat = values.flat().filter(Number.isFinite);
  if (!flat.length) return;
  const low = Math.min(...flat),
    high = Math.max(...flat),
    range = high - low || 1,
    colors = ["#9ee6c3", "#eec986", "#a9b8ff", "#f5a9b8"];
  const times = telemetryRows.map((r) => Number(r[telemetryTimeColumn]));
  const first = times[0],
    span = times[times.length - 1] - first || 1;
  for (let d = 0; d < Math.min(12, values[0].length); d++) {
    ctx.strokeStyle = colors[d % colors.length];
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = 35 + ((times[i] - first) / span) * (c.width - 45),
        y = 10 + (1 - (v[d] - low) / range) * (c.height - 25);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }
  ctx.fillStyle = "#92a2b5";
  ctx.font = "11px sans-serif";
  ctx.fillText(high.toFixed(2), 0, 12);
  ctx.fillText(low.toFixed(2), 0, c.height - 12);
}
$("telemetry-channel").onchange = plotTelemetry;
document.addEventListener("keydown", (e) => {
  if (
    ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName) ||
    $("dialog").open
  )
    return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    $(e.shiftKey ? "redo" : "undo").click();
  } else if (e.code === "Space") {
    e.preventDefault();
    $("play").click();
  } else if (e.key === "[") $("mark-start").click();
  else if (e.key === "]") $("mark-end").click();
  else if (e.key === "Enter" && spatial.has($("kind").value))
    $("finish").click();
});
run(async () => {
  await refreshLibrary();
  notice("Local project ready. Completed edits are saved automatically.");
})();

$("camera-settings").onclick = () => {
  if (!camera) return;
  dialog(
    "Camera synchronization",
    [
      {
        name: "offset",
        label: "Episode time at source time zero (seconds)",
        value: camera.offset,
      },
      {
        name: "clock_scale",
        label: "Clock scale (episode seconds / source second)",
        value: camera.clock_scale,
      },
    ],
    "Mapping: episode time = source time × clock scale + offset. Existing annotation timestamps stay fixed; invalid changes are rejected.",
    async (values) => {
      await api("/api/put", {
        record: {
          ...camera,
          offset: Number(values.offset),
          clock_scale: Number(values.clock_scale),
        },
      });
      await loadEpisode(episode.id);
      notice("Camera synchronization saved.");
    },
  );
};

$("import-images").onclick = () =>
  dialog(
    "Import annotations",
    [
      {
        name: "path",
        label: "Local annotation file (.json / .yaml / .xml)",
        required: true,
      },
      {
        name: "format",
        label: "Format",
        options: [
          ["coco", "COCO instances"],
          ["yolo", "Ultralytics YOLO"],
          ["cvat", "CVAT for images 1.1"],
          ["cvat-video", "CVAT video tracks"],
        ],
      },
      {
        name: "video_path",
        label: "Local video matching CVAT frames",
        formats: ["cvat-video"],
        required: true,
      },
      {
        name: "media_root",
        formats: ["coco", "cvat"],
        label:
          "Image root (COCO / CVAT; defaults to annotation file directory)",
      },
      {
        name: "task",
        label: "YOLO task",
        formats: ["yolo"],
        options: [
          ["detect", "Detection boxes"],
          ["segment", "Segmentation polygons"],
          ["pose", "Pose skeletons"],
        ],
      },
      {
        name: "split",
        label: "COCO / CVAT split",
        options: [
          ["unassigned", "Unassigned"],
          ["train", "Train"],
          ["val", "Validation"],
          ["test", "Test"],
        ],
      },
    ],
    "Imports all supported labels as one undoable edit. COCO/CVAT support masks and skeletons; CVAT tracks require the original video. Multipart COCO polygons must be encoded as RLE. YOLO reads directory splits and needs the annotation-io extra.",
    async (values) => {
      await api("/api/import-images", values);
      await refreshLibrary();
      notice("Annotations imported. The entire import can be undone.");
    },
  );
