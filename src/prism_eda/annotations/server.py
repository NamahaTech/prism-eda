"""Loopback-only, authenticated editor server. No remote services or uploads."""

from __future__ import annotations

import io
import json
import mimetypes
import secrets
import threading
import webbrowser
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

from .media import inspect_media, telemetry_window
from .models import RECORD_TYPES, Episode, Stream
from .store import ConflictError

if TYPE_CHECKING:
    from .project import AnnotationProject

ASSETS = Path(__file__).parent / "assets"
MAX_BODY = 8 * 1024 * 1024


@dataclass
class EditorServer:
    """A running editor. Keep Python alive; call close() when finished."""

    server: ThreadingHTTPServer
    thread: threading.Thread
    url: str

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def __enter__(self) -> EditorServer:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def serve(
    project: AnnotationProject, *, port: int = 0, open_browser: bool = True
) -> EditorServer:
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Media URLs contain a session capability; never log them.
            pass

        def _allowed(self, *, authenticated: bool = True) -> bool:
            host = f"127.0.0.1:{cast(ThreadingHTTPServer, self.server).server_port}"
            if self.headers.get("Host") != host:
                self.send_error(403)
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{host}":
                self.send_error(403)
                return False
            if authenticated:
                query = parse_qs(urlparse(self.path).query)
                supplied = self.headers.get(
                    "X-Annotation-Token", query.get("token", [""])[0]
                )
                if not secrets.compare_digest(supplied, token):
                    self.send_error(403)
                    return False
            return True

        def _headers(self, status: int, content_type: str, length: int) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; "
                "media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; connect-src 'self'; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )

        def _bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self._headers(status, content_type, len(data))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, payload: Any, status: int = 200) -> None:
            self._bytes(
                json.dumps(payload, allow_nan=False).encode(),
                "application/json",
                status,
            )

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            static = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
            if not self._allowed(authenticated=path not in static):
                return
            try:
                if path in static:
                    target = ASSETS / static[path]
                    self._bytes(
                        target.read_bytes(),
                        mimetypes.guess_type(target)[0] or "text/plain",
                    )
                elif path == "/api/episodes":
                    self._json(
                        {
                            "episodes": project.records("episode"),
                            "revision": project.revision,
                        }
                    )
                elif path == "/api/snapshot":
                    query = parse_qs(urlparse(self.path).query)
                    episode_id = query.get("episode", [None])[0]
                    if not episode_id:
                        raise ValueError("Choose an episode")
                    self._json(project.snapshot(episode_id))
                elif path == "/api/telemetry":
                    query = parse_qs(urlparse(self.path).query)
                    stream = project.get(query["stream"][0])
                    if stream["type"] != "stream" or stream["kind"] != "telemetry":
                        raise ValueError("Not a telemetry stream")
                    self._json(
                        telemetry_window(
                            stream, float(query["start"][0]), float(query["end"][0])
                        )
                    )
                elif path == "/api/report":
                    self._bytes(project.profile().render_html().encode(), "text/html")
                elif path.startswith("/media/"):
                    self._media(path.removeprefix("/media/"))
                else:
                    self.send_error(404)
            except (ValueError, KeyError, OSError) as exc:
                self._json({"error": str(exc)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _media(self, stream_id: str) -> None:
            stream = project.get(stream_id)
            if stream["type"] != "stream" or stream["kind"] not in {"image", "video"}:
                raise ValueError("Not a visual stream")
            path = Path(stream["path"])
            if stream["kind"] == "image":
                with Image.open(path) as image:
                    output = io.BytesIO()
                    ImageOps.exif_transpose(image).convert("RGB").save(
                        output, format="PNG"
                    )
                    self._bytes(output.getvalue(), "image/png")
                return
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            requested = self.headers.get("Range")
            if requested:
                try:
                    unit, spec = requested.split("=", 1)
                    lo, hi = spec.split("-", 1)
                    if unit != "bytes" or "," in spec:
                        raise ValueError()
                    start = int(lo) if lo else max(0, size - int(hi))
                    end = min(size - 1, int(hi)) if lo and hi else size - 1
                    if not 0 <= start <= end < size:
                        raise ValueError()
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            self._headers(
                status, mimetypes.guess_type(path)[0] or "video/mp4", end - start + 1
            )
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = end - start + 1
                while remaining:
                    data = handle.read(min(remaining, 256 * 1024))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)

        def do_POST(self) -> None:
            if not self._allowed():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    self._json({"error": "Request exceeds the 8 MiB limit"}, 413)
                    return
                body = json.loads(self.rfile.read(length))
                path = urlparse(self.path).path
                revision = body.get("revision")
                if type(revision) is not int:
                    raise ValueError("An expected project revision is required")
                if path == "/api/put":
                    value = dict(body["record"])
                    kind = value.pop("type")
                    project.put(RECORD_TYPES[kind](**value), expected_revision=revision)
                elif path == "/api/delete":
                    project.delete(body["id"], expected_revision=revision)
                elif path == "/api/undo":
                    project.undo(expected_revision=revision)
                elif path == "/api/redo":
                    project.redo(expected_revision=revision)
                elif path == "/api/add-media":
                    source = Path(body["path"]).expanduser().resolve(strict=True)
                    info = inspect_media(source)
                    episode_id = body.get("episode_id")
                    records = []
                    if not episode_id:
                        episode = Episode(
                            name=body.get("name") or source.stem,
                            duration=info["duration"],
                        )
                        episode_id = episode.id
                        records.append({"type": "episode", **asdict(episode)})
                    stream = Stream(
                        episode_id=episode_id,
                        name=body.get("name") or source.stem,
                        path=str(source),
                        offset=float(body.get("offset", 0)),
                        **info,
                    )
                    records.append({"type": "stream", **asdict(stream)})
                    project.edit(records, expected_revision=revision)
                    self._json({"episode_id": episode_id, "revision": project.revision})
                    return
                elif path == "/api/import-lerobot":
                    if revision != project.revision:
                        raise ConflictError("Project changed; reload first")
                    project.import_lerobot(body["path"], episodes=body.get("episodes"))
                elif path == "/api/import-images":
                    if revision != project.revision:
                        raise ConflictError("Project changed; reload first")
                    options = (
                        {"task": body.get("task", "detect")}
                        if body["format"] == "yolo"
                        else {
                            "media_root": body.get("media_root") or None,
                            "split": body.get("split", "unassigned"),
                        }
                    )
                    if body["format"] == "cvat-video":
                        project.import_cvat_video(
                            body["path"],
                            video_path=body["video_path"],
                            split=body.get("split", "unassigned"),
                        )
                    else:
                        project.import_images(
                            body["path"], format=body["format"], **options
                        )
                elif path == "/api/export":
                    if revision != project.revision:
                        raise ConflictError("Project changed; reload first")
                    if body.get("format") == "native":
                        project.export(
                            body["path"], copy_media=bool(body.get("copy_media"))
                        )
                    elif body.get("format") == "cvat-video":
                        project.export_cvat_video(
                            body["path"],
                            stream_id=body["stream_id"],
                            allow_lossy=body.get("allow_lossy") is True,
                            copy_media=bool(body.get("copy_media")),
                        )
                    elif body.get("format") in {
                        "coco",
                        "cvat",
                        "yolo-detect",
                        "yolo-segment",
                        "yolo-pose",
                    }:
                        image_format = body["format"]
                        kwargs = {}
                        if image_format.startswith("yolo-"):
                            kwargs["task"] = image_format.split("-", 1)[1]
                            image_format = "yolo"
                        project.export_images(
                            body["path"],
                            format=image_format,
                            allow_lossy=body.get("allow_lossy") is True,
                            episode_ids=(
                                [body["episode_id"]]
                                if body.get("image_scope") == "current"
                                else None
                            ),
                            **kwargs,
                        )
                    elif body.get("format") == "subepisode":
                        from .windows import derive_subepisode

                        derive_subepisode(
                            project,
                            body["episode_id"],
                            body["path"],
                            start=float(body["start"]),
                            end=float(body["end"]),
                        )
                    else:
                        export_format = body["format"]
                        modality = None
                        if export_format == "gr00t":
                            all_episodes = project.records("episode")
                            modalities = [
                                e["metadata"].get("source_modality")
                                for e in all_episodes
                            ]
                            if (
                                not modalities
                                or not modalities[0]
                                or any(m != modalities[0] for m in modalities)
                            ):
                                raise ValueError(
                                    "GR00T needs a shared source modality.json; "
                                    "use the Python API for a custom mapping"
                                )
                            modality = modalities[0]
                            export_format = "v2.1"
                        project.export_lerobot(
                            body["path"],
                            version=export_format,
                            language=body.get("language", "episode"),
                            modality=modality,
                        )
                else:
                    self.send_error(404)
                    return
                self._json({"revision": project.revision})
            except ConflictError as exc:
                self._json({"error": str(exc)}, 409)
            except (
                ValueError,
                KeyError,
                OSError,
                TypeError,
                RuntimeError,
                ImportError,
            ) as exc:
                self._json({"error": str(exc)}, 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/#token={token}"
    if open_browser:
        webbrowser.open(url)
    return EditorServer(server, thread, url)
