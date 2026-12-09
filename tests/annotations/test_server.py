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
