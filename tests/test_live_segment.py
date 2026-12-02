import gc
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path

import av
from PIL import Image, ImageDraw

from embedding.contracts import file_sha256, normalized
from team_search import live_pixel
from team_search.live_store import LiveStore
from tests.test_embedding import TestEncoder as FixtureEncoder


class LiveSegmentTests(unittest.TestCase):
    def test_clip_without_tracks_survives_restart_and_duplicate_delivery(self):
        config = {"crop_margin_ratio": 0.1, "batch_size_cpu": 2}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            root = Path(temp)
            video = root / "upload.mp4"
            with av.open(str(video), "w") as output:
                stream = output.add_stream("libx264", rate=5)
                stream.width = stream.height = 64
                for color in ("black", "white"):
                    for packet in stream.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 64), color))):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            key = file_sha256(video)
            store = LiveStore(root, config, FixtureEncoder())
            try:
                video.rename(root / "uploads" / key)
                for _ in range(2):
                    store.submit("clip", key, "test.mp4")
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    jobs = store.status()
                    if jobs[0]["state"] in ("ready", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(len(jobs), 1)
                self.assertEqual(jobs[0]["state"], "ready", jobs[0]["error"])
                self.assertGreater(jobs[0]["vectors"], 0)
            finally:
                store.close()
            restored = LiveStore(root, config, FixtureEncoder())
            try:
                engine, media = restored.catalog[key]
                self.assertEqual(len(engine.items), jobs[0]["vectors"])
                self.assertEqual(file_sha256(media[key][0]), key)
                del engine
            finally:
                restored.close()

    def test_long_clip_over_two_minutes_indexes_original_and_prewarms_pixel_search(self):
        config = {"crop_margin_ratio": 0.1, "batch_size_cpu": 8}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            root = Path(temp)
            video = root / "long_upload.mp4"
            # 390 s (6.5 min) clip at 2 fps: exceeds both the old 120 s cap and 5 min pixel slice.
            with av.open(str(video), "w") as output:
                stream = output.add_stream("libx264", rate=2)
                stream.width = stream.height = 64
                stream.pix_fmt = "yuv420p"
                base_img = Image.new("RGB", (64, 64), (10, 10, 10))
                early_img = base_img.copy()
                ImageDraw.Draw(early_img).rectangle((8, 8, 36, 36), fill=(240, 40, 40))
                late_img = base_img.copy()
                ImageDraw.Draw(late_img).rectangle((24, 20, 56, 56), fill=(40, 240, 40))
                black = av.VideoFrame.from_image(base_img)
                early = av.VideoFrame.from_image(early_img)
                late = av.VideoFrame.from_image(late_img)
                for idx in range(780):
                    sec = idx / 2
                    src = early if 30 <= sec < 32 else late if 350 <= sec < 352 else black
                    frame = src.reformat(width=64, height=64, format="yuv420p")
                    for packet in stream.encode(frame):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)

            key = file_sha256(video)
            encoder = FixtureEncoder()
            store = LiveStore(root, config, encoder)
            engine = None
            try:
                video.rename(root / "uploads" / key)
                store.submit("clip", key, "night_store_6m30s.mp4")
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    jobs = store.status()
                    if jobs[0]["state"] in ("ready", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(jobs[0]["state"], "ready", jobs[0]["error"])
                engine, _ = store.catalog[key]
                stamps = [item["timestamp_ms"] for item in engine.items]
                self.assertTrue(any(stamp >= 350_000 for stamp in stamps))

                query_vec = normalized([[1] * encoder.dim], encoder.dim)
                with patch.object(av, "open", wraps=av.open) as open_video:
                    results, total_windows, total_embeddings = live_pixel.search(
                        store.catalog, set(), query_vec, SimpleNamespace(), store, full=False, limit=50
                    )
                    self.assertEqual(open_video.call_count, 0)
                self.assertGreater(total_windows, 0)
                self.assertEqual(total_embeddings, total_windows * 6)
                self.assertTrue(any(r["start_ms"] <= 350_000 < r["end_ms"] for r in results))
            finally:
                engine = None
                store.close()
                gc.collect()
