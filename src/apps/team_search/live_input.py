"""Index one completed video segment, long recording, or B handoff."""
import hashlib
import json
import math
import time
from pathlib import Path

import av

from embedding.contracts import SCHEMA, file_sha256, read_jsonl, within, write_jsonl
from embedding.pipeline import build_index
from embedding.track_input import SequentialVideoReader
from sampling.core import run_sampling
from sampling.motion import gray_frame
from .__main__ import ROOT
from .demo import make_demo
from .inputs import build_index_from_team


T8_SOURCE = "b_litedetr_nom30_800_t8"
MAX_CLIP_DURATION_MS = 24 * 60 * 60 * 1000
MAX_FRAME_PIXELS = 16_000_000
SHORT_CLIP_MS = 120_000
MAX_SCAN_CANDIDATES = 3600
MAX_LONG_CLIP_SCENES = 360


def _thin_candidates(candidates, step_ms):
    kept = []
    previous = -step_ms
    for item in candidates:
        stamp = item[0]["timestamp_ms"]
        if stamp - previous >= step_ms:
            kept.append(item)
            previous = stamp
    return kept


def decoded(path, *, step_ms=200):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or 0)
        first_pts = None
        previous = -step_ms
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None and rate <= 0:
                raise ValueError("영상 프레임 시각을 읽을 수 없습니다.")
            if frame.time is not None and first_pts is None:
                first_pts = frame.time
            stamp = round(1000 * (frame.time - first_pts if frame.time is not None else index / rate))
            if stamp > MAX_CLIP_DURATION_MS or frame.width * frame.height > MAX_FRAME_PIXELS:
                raise ValueError("영상은 최대 24시간, 1,600만 화소 이하만 등록할 수 있습니다.")
            if stamp - previous >= step_ms:
                yield index, stamp, frame, rate
                previous = stamp


def _scan_clip(path, key, name, *, precompute_motion=False, on_progress=None):
    step_ms = 200
    candidates = []
    last_stamp = 0
    width = height = 0
    rate = 0.0
    length = 0
    last_report = time.monotonic()

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or 0)
        if stream.duration and stream.time_base:
            length = round(float(stream.duration * stream.time_base) * 1000)
        elif container.duration:
            length = round(float(container.duration / av.time_base) * 1000)
        first_pts = None
        previous = -step_ms
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None and rate <= 0:
                raise ValueError("영상 프레임 시각을 읽을 수 없습니다.")
            if frame.time is not None and first_pts is None:
                first_pts = frame.time
            stamp = round(1000 * (frame.time - first_pts if frame.time is not None else index / rate))
            if stamp > MAX_CLIP_DURATION_MS or frame.width * frame.height > MAX_FRAME_PIXELS:
                raise ValueError("영상은 최대 24시간, 1,600만 화소 이하만 등록할 수 있습니다.")
            if stamp > last_stamp:
                last_stamp = stamp
            width, height = frame.width, frame.height

            if stamp > SHORT_CLIP_MS and step_ms < 1000:
                step_ms = 1000
                candidates = _thin_candidates(candidates, step_ms)
                previous = candidates[-1][0]["timestamp_ms"] if candidates else -step_ms
            if len(candidates) >= MAX_SCAN_CANDIDATES * 2:
                step_ms *= 2
                candidates = _thin_candidates(candidates, step_ms)
                previous = candidates[-1][0]["timestamp_ms"] if candidates else -step_ms

            if stamp - previous >= step_ms:
                row = dict(schema_version=SCHEMA, video_id=key, frame_index=index, timestamp_ms=stamp,
                           requested_timestamp_ms=stamp, width=width, height=height,
                           decode_status="success", detector_status="skipped")
                motion_data = None
                if precompute_motion:
                    rgb = frame.to_ndarray(format="rgb24")
                    motion_data = (gray_frame(rgb, row), hashlib.sha256(rgb.tobytes()).hexdigest())
                candidates.append((row, motion_data))
                previous = stamp

                if on_progress is not None and time.monotonic() - last_report >= 1.0:
                    last_report = time.monotonic()
                    if length > 0:
                        pct = min(99, round(stamp * 100 / length))
                        on_progress(f"영상 스캔 {pct}% ({stamp // 1000}초)")
                    else:
                        on_progress(f"영상 스캔 중 ({stamp // 1000}초)")

    if not candidates:
        raise ValueError("디코딩할 프레임이 없습니다.")
    frames = [row for row, _ in candidates]
    tail_stamp = frames[-1]["timestamp_ms"] if last_stamp <= SHORT_CLIP_MS else last_stamp
    duration = max(length, tail_stamp + max(1, round(1000 / (rate or 1))))
    if duration > MAX_CLIP_DURATION_MS:
        raise ValueError("각 영상은 최대 24시간입니다.")
    manifest = [dict(schema_version=SCHEMA, video_id=key, dataset="upload", camera_id="upload",
                     relative_path=path.name, width=width, height=height, duration_ms=duration,
                     fps=rate or 1, source_offset_ms=0, available_start_ms=0, available_end_ms=duration,
                     split="dev", file_sha256=file_sha256(path), display_name=name)]
    precomputed = {row["frame_index"]: data for row, data in candidates if data is not None}
    return manifest, frames, precomputed, step_ms


def clip_inputs(path, key, name):
    manifest, frames, _, _ = _scan_clip(path, key, name, precompute_motion=False)
    return manifest, frames


def process_segment(kind, key, name, source, stage, config, encoder, *,
                    cache=ROOT / ".cache/embedding",
                    vision_config=ROOT / "src/pipeline/b_detection_tracking/configs/vision.yaml",
                    on_progress=None):
    stage = Path(stage)
    work = stage / "input"
    work.mkdir()
    tracks, exclusions = [], []
    precomputed = None
    step_ms = 200
    if kind == "clip":
        root = source.parent
        manifests, frames, precomputed, step_ms = _scan_clip(
            source, key, name, precompute_motion=True, on_progress=on_progress
        )
        policy = "motion"
    elif kind == "demo":
        make_demo(work)
        root = work
        manifests = read_jsonl(root / "manifest.jsonl")
        frames = read_jsonl(root / "frames.jsonl")
        tracks = read_jsonl(root / "tracks.jsonl")
        policy = "hybrid"
    else:
        root = source
        manifests, frames, tracks = [read_jsonl(within(root, name + ".jsonl"))
                                     for name in ("manifest", "frames", "tracks")]
        if kind == "b_t8" and {(row["track_source_id"], row["source"], row["class_name"]) for row in tracks} != {
            (T8_SOURCE, "pred", "person")
        }:
            raise ValueError("B 객체 개선 검색에는 T8 사람 추적 인계가 필요합니다.")
        exclusion_file = within(root, "query_exclusions.jsonl")
        if exclusion_file.exists():
            exclusions = read_jsonl(exclusion_file)
        policy = "hybrid"
    if not manifests or any(row["split"] != "dev" for row in manifests):
        raise ValueError("라이브 검색에는 dev 분할 영상만 등록할 수 있습니다.")
    statuses = (read_jsonl(within(root, "video_status.jsonl")) if kind in ("handoff", "b_t8") else
                [dict(video_id=m["video_id"], available_end_ms=m["available_end_ms"],
                      video_status="completed") for m in manifests])
    settings = json.loads((ROOT / "configs/sampling/person" / (policy + ".yaml")).read_text(encoding="utf-8"))
    if not tracks:
        settings["track_source_id"] = "segment-" + key
    if kind == "clip":
        duration_ms = manifests[0]["available_end_ms"] - manifests[0]["available_start_ms"]
        if duration_ms > SHORT_CLIP_MS:
            minutes = max(1.0, duration_ms / 60000)
            per_min = max(1, min(settings["sampling"]["max_scene_per_minute"],
                                 math.ceil(MAX_LONG_CLIP_SCENES / minutes)))
            min_gap = max(settings["sampling"]["min_scene_gap_ms"], step_ms,
                          duration_ms // MAX_LONG_CLIP_SCENES)
            settings = {**settings, "sampling": {**settings["sampling"],
                        "min_scene_gap_ms": int(min_gap), "max_scene_per_minute": int(per_min)}}
        events, samples, summary = run_sampling(
            settings, manifests, frames, tracks, statuses, exclusions, key,
            frame_loader=lambda frame: precomputed[frame["frame_index"]],
        )
        if not samples and frames:
            fallback_step = max(1000, duration_ms // 6)
            fallback_settings = {
                **settings,
                "sampling": {
                    **settings["sampling"],
                    "policy": "uniform",
                    "fixed_step_ms": int(fallback_step),
                    "min_scene_gap_ms": 1,
                },
            }
            events, samples, summary = run_sampling(
                fallback_settings, manifests, frames, tracks, statuses, exclusions, key,
            )
            summary = {**summary, "fallback_uniform": True}
    else:
        events, samples, summary = run_sampling(settings, manifests, frames, tracks, statuses, exclusions, key)
    write_jsonl(stage / "events.jsonl", events)
    write_jsonl(stage / "samples.jsonl", samples)
    write_jsonl(stage / "manifest.jsonl", manifests)
    (stage / "selection.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    if not samples:
        raise ValueError("이 구간에서 검색에 사용할 장면이 선택되지 않았습니다.")
    if on_progress is not None:
        on_progress(f"선별 장면 {len(samples)}개 임베딩 중")
    if kind == "b_t8":
        if len(manifests) != 1:
            raise ValueError("T8 인계는 한 영상씩 등록하세요.")
        video = manifests[0]
        path = within(root, video["relative_path"])
        ordered = sorted(frames, key=lambda f: f["timestamp_ms"])
        with SequentialVideoReader(path, video, ordered) as reader:
            def read_selected(vid, stamp):
                frame = reader.read_frame(vid, stamp)
                return dict(frame, image_rgb=frame["rgb"])

            batch = config["batch_size_gpu" if encoder.device.startswith("cuda") else "batch_size_cpu"]
            status = build_index(stage / "samples.jsonl", stage / "manifest.jsonl", root, stage / "index",
                                 cache, read_selected, encoder, "b-cctv-frame-reader-pyav-v1",
                                 config["crop_margin_ratio"], batch)
    else:
        status = build_index_from_team(manifest=stage / "manifest.jsonl", data_root=root,
                                       output=stage / "index", cache=cache,
                                       embedding_config=config, encoder=encoder,
                                       vision_config=vision_config,
                                       samples=stage / "samples.jsonl")
    if status["status"] != "success":
        raise ValueError("임베딩 실패 " + str(read_jsonl(stage / "index/errors.jsonl")[:1]))
    count = len(events) if policy != "motion" else summary.get("motion_candidate_count", len(samples))
    return count, len(samples)
