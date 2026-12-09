import json
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

import pytest

from prism_eda.annotations import AnnotationProject, Stream


def test_loopback_capability_revision_and_video_ranges(tmp_path):
    project = AnnotationProject.create(tmp_path / "project")
    episode = project.add_episode("Demo", 2)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"0123456789")
    stream = Stream(episode.id, "Front", str(video), width=100, height=80)
    project.put(stream)
    with project.serve(open_browser=False) as editor:
        parsed = urlparse(editor.url)
        base = f"http://{parsed.netloc}"
        token = parse_qs(parsed.fragment)["token"][0]
        assert b"Annotation studio" in urlopen(base).read()
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/api/episodes")
        assert error.value.code == 403
        headers = {"X-Annotation-Token": token}
        data = json.load(urlopen(Request(base + "/api/episodes", headers=headers)))
        assert data["episodes"][0]["id"] == episode.id
        with pytest.raises(HTTPError) as error:
            urlopen(
                Request(
                    base + "/api/episodes",
                    headers={**headers, "Origin": "https://evil.example"},
                )
            )
        assert error.value.code == 403
        response = urlopen(
            Request(
                base + f"/media/{stream.id}", headers={**headers, "Range": "bytes=2-5"}
            )
        )
        assert response.status == 206
        assert response.read() == b"2345"
        assert response.headers["Content-Range"] == "bytes 2-5/10"
        with pytest.raises(HTTPError) as error:
            urlopen(
                Request(
                    base + "/api/undo",
                    headers={**headers, "Content-Type": "application/json"},
                    data=json.dumps({"revision": 0}).encode(),
                )
            )
        assert error.value.code == 409
        assert (
            not urlopen(Request(base + "/api/report", headers=headers))
            .read()
            .startswith(b'{"error"')
        )


def test_image_import_export_api_is_atomic_and_revision_checked(tmp_path):
    from PIL import Image

    Image.new("RGB", (100, 80)).save(tmp_path / "image.png")
    source = tmp_path / "annotations.json"
    source.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "image.png", "width": 100, "height": 80}
                ],
                "categories": [{"id": 1, "name": "cup"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]}
                ],
            }
        )
    )
    project = AnnotationProject.create(tmp_path / "project")
    with project.serve(open_browser=False) as editor:
        parsed = urlparse(editor.url)
        base = f"http://{parsed.netloc}"
        headers = {
            "X-Annotation-Token": parse_qs(parsed.fragment)["token"][0],
            "Content-Type": "application/json",
        }

        def post(route, **body):
            return json.load(
                urlopen(
                    Request(
                        base + route, headers=headers, data=json.dumps(body).encode()
                    )
                )
            )

        post(
            "/api/import-images",
            revision=0,
            path=str(source),
            format="coco",
            split="train",
        )
        assert len(project.records("annotation")) == 1
        with pytest.raises(HTTPError) as error:
            post("/api/import-images", revision=0, path=str(source), format="coco")
        assert error.value.code == 409
        post(
            "/api/export",
            revision=project.revision,
            path=str(tmp_path / "export"),
            format="yolo-detect",
            image_scope="current",
            episode_id=project.records("episode")[0]["id"],
        )
        assert (tmp_path / "export/data.yaml").is_file()
        malformed = tmp_path / "bad.xml"
        malformed.write_text("<annotations>")
        before = project.snapshot()
        with pytest.raises(HTTPError) as error:
            post(
                "/api/import-images",
                revision=project.revision,
                path=str(malformed),
                format="cvat",
            )
        assert error.value.code == 400
        assert project.snapshot() == before
