"""Tests for realistic small-business-owner edge cases in live CCTV search."""

import io
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import av
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from embedding.contracts import file_sha256, normalized
from team_search import live
from tests.test_embedding import TestEncoder as FixtureEncoder


@pytest.fixture
def live_env(monkeypatch):
    class Encoder(FixtureEncoder):
        def encode_text(self, texts):
            return normalized([[1] * self.dim for _ in texts], self.dim)

    class Chat:
        ready = True

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def chat(self, *_):
            return "검색 후보를 확인하세요."

    monkeypatch.setattr(live, "get_config", lambda _: {"crop_margin_ratio": 0.1, "batch_size_cpu": 2})
    monkeypatch.setattr(live, "create_encoder", lambda _: Encoder())
    monkeypatch.setattr(live, "ensure_assets", lambda *_: {"server_path": None, "model_path": None})
    monkeypatch.setattr(live, "LocalLLM", Chat)

    with TemporaryDirectory(dir=live.ROOT) as directory:
        root = Path(directory)
        args = SimpleNamespace(store=root / "live", llm_port=0)
        yield root, args


def _make_video(path: Path, colors: list[str], frames_per_color: int = 5, fps: int = 5):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for color in colors:
            img = Image.new("RGB", (64, 64), color)
            for _ in range(frames_per_color):
                frame = av.VideoFrame.from_image(img).reformat(width=64, height=64, format="yuv420p")
                for packet in stream.encode(frame):
                    output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def _wait_ready(client: TestClient, job_id: str, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        jobs = client.get("/api/status").json()["jobs"]
        job = next((row for row in jobs if row["id"] == job_id), None)
        if job and job["state"] in ("ready", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"{job_id} did not finish within {timeout}s")


def test_static_night_video_uses_uniform_fallback_and_supports_clip_export_webp_and_delete(live_env):
    root, args = live_env
    # Completely static dark clip (zero motion between frames)
    clip = root / "quiet_night.mp4"
    _make_video(clip, ["black"], frames_per_color=15, fps=5)
    raw_bytes = clip.read_bytes()
    key = file_sha256(clip)

    with TestClient(live.create_app(args), base_url="http://127.0.0.1") as client:
        resp = client.post("/api/events/clip?name=quiet_night.mp4", content=raw_bytes)
        assert resp.status_code == 202
        job = _wait_ready(client, key)
        assert job["state"] == "ready", job["error"]
        assert job["vectors"] > 0
        assert job["size_bytes"] == len(raw_bytes)

        # Text search works on the quiet fallback-indexed video
        search = client.post("/search?retrieval_only=true", json={"text": "빈 매장", "video_ids": [key]})
        assert search.status_code == 200
        first = search.json()["results"][0]
        assert first["video_id"] == key

        # Evidence MP4 clip export works and produces a valid decodable MP4
        clip_url = first["video_url"].replace("/video", "/clip") + "?start_ms=0&end_ms=2000"
        exported = client.get(clip_url)
        assert exported.status_code == 200
        assert exported.headers["content-type"] == "video/mp4"
        assert "attachment" in exported.headers.get("content-disposition", "")
        with av.open(io.BytesIO(exported.content)) as container:
            decoded_frames = list(container.decode(video=0))
            assert len(decoded_frames) > 0

        # WebP reference photo search is accepted
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "gray").save(buf, format="WEBP")
        img_resp = client.post(
            "/search/image",
            files={"image": ("phone.webp", buf.getvalue(), "image/webp")},
            data={"gallery_id": "gallery_dev", "top_k": "3"},
        )
        assert img_resp.status_code == 200
        assert len(img_resp.json()["results"]) > 0

        # Delete uploaded video frees disk and removes job from status
        deleted = client.delete(f"/api/events/{key}")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": key}
        assert not (Path(args.store) / "uploads" / key).exists()
        assert not (Path(args.store) / "indexes" / key).exists()
        assert all(j["id"] != key for j in client.get("/api/status").json()["jobs"])
        assert client.delete(f"/api/events/{key}").status_code == 404


def test_disk_space_precheck_returns_507(live_env, monkeypatch):
    root, args = live_env
    clip = root / "sample.mp4"
    _make_video(clip, ["black", "white"], frames_per_color=3, fps=5)

    monkeypatch.setattr(
        live.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(total=10**9, used=10**9 - 1024, free=1024),
    )

    with TestClient(live.create_app(args), base_url="http://127.0.0.1") as client:
        resp = client.post("/api/events/clip?name=sample.mp4", content=clip.read_bytes())
        assert resp.status_code == 507
        assert "저장 공간" in resp.json()["detail"]
