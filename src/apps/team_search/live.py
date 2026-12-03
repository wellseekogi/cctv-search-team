"""Single-process loopback event ingestion, search and grounded chat."""
import argparse
import errno
import hashlib
import io
import json
import mimetypes
import os
import re
import shutil
import socket
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import av
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from embedding import create_encoder
from embedding.contracts import within
from rag.assets import ensure_assets
from rag.runtime import LocalLLM
from .__main__ import ROOT, get_config
from .live_store import LiveStore
from .full import add_full_options, full_catalog, playback_file
from .demo import DEMO_KEY, DEMO_NAME
from . import live_pixel


SearchVersion = Literal["original", "b_t8", "pixel"]
DEFAULT_MAX_CLIP_MIB = 16 * 1024
MAX_CLIP_SECONDS = 24 * 60 * 60
MIN_FREE_DISK_BYTES = 256 * 1024 * 1024
MAX_EXPORT_CLIP_SECONDS = 120.0

UI_ROOT = Path(__file__).resolve().parent.parent / "ui"


def _extract_clip_mp4(source_path: Path, start_s: float, end_s: float) -> Path:
    """Decode [start_s, end_s] from source_path and re-encode a browser-safe H.264 MP4."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        written = 0
        with av.open(str(source_path)) as inp:
            in_stream = inp.streams.video[0]
            in_stream.thread_type = "AUTO"
            rate = float(in_stream.average_rate or 0)
            fps = max(1, min(60, round(rate))) if rate > 0 else 15
            if start_s > 0.5:
                try:
                    inp.seek(int(max(0.0, start_s - 1.0) * av.time_base))
                except av.AVError:
                    pass
            with av.open(str(out_path), mode="w") as out:
                out_stream = None
                first_pts = None
                for idx, frame in enumerate(inp.decode(in_stream)):
                    t = frame.time if frame.time is not None else (idx / fps)
                    if first_pts is None and start_s <= 0.5:
                        first_pts = t
                    rel_t = t - (first_pts or 0.0)
                    if rel_t < start_s:
                        continue
                    if rel_t > end_s and written > 0:
                        break
                    if out_stream is None:
                        w = frame.width - (frame.width % 2)
                        h = frame.height - (frame.height % 2)
                        out_stream = out.add_stream("libx264", rate=fps)
                        out_stream.width = max(2, w)
                        out_stream.height = max(2, h)
                        out_stream.pix_fmt = "yuv420p"
                        out_stream.options = {"preset": "veryfast", "crf": "23"}
                    reformatted = frame.reformat(width=out_stream.width, height=out_stream.height, format="yuv420p")
                    reformatted.pts = written
                    for packet in out_stream.encode(reformatted):
                        out.mux(packet)
                    written += 1
                if out_stream is not None:
                    for packet in out_stream.encode():
                        out.mux(packet)
        if written == 0:
            raise ValueError("지정한 구간에서 영상을 추출하지 못했습니다.")
        return out_path
    except Exception:
        out_path.unlink(missing_ok=True)
        raise


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1200)


class Search(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=4)
    gallery_id: str | None = None
    video_ids: list[str] | None = None
    representation: Literal["combined", "scene", "object"] = "combined"
    search_version: SearchVersion = "original"
    top_k: int = Field(default=3, ge=1, le=50)


def create_app(args):
    generation = threading.Lock()
    max_clip_mib = getattr(args, "max_clip_mib", None) or DEFAULT_MAX_CLIP_MIB
    max_clip_bytes = max_clip_mib * 1024 * 1024

    @asynccontextmanager
    async def lifespan(app):
        config = get_config(args)
        encoder = create_encoder(config)
        app.state.full = full_catalog(args, config, encoder) if getattr(args, "full", False) else {}
        asset_root = ROOT / "models/local-rag"
        sibling = ROOT.parent / "cctv-search/models/local-rag"
        if not asset_root.exists() and sibling.is_dir():
            asset_root = sibling
        assets = ensure_assets(ROOT / "configs/rag/rag-model.json", asset_root)
        with LocalLLM(assets["server_path"], assets["model_path"], port=args.llm_port,
                      log_dir=args.store, context=4096, output_tokens=256, request_timeout=150) as llm:
            app.state.llm = llm
            store = app.state.store = LiveStore(args.store, config, encoder)
            try:
                yield
            finally:
                store.close()

    app = FastAPI(title="CCTV 실시간 검색", lifespan=lifespan)

    @app.middleware("http")
    async def local_only(request, call_next):
        host = request.headers.get("host", "")
        if host.split(":")[0] not in {"localhost", "127.0.0.1"}:
            return JSONResponse({"detail": "로컬 주소를 사용하세요."}, status_code=403)
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != host:
            return JSONResponse({"detail": "같은 주소에서 요청하세요."}, status_code=403)
        return await call_next(request)

    @app.get("/")
    def home():
        return RedirectResponse("/ui/")

    @app.get("/api/status")
    def status():
        store = app.state.store
        full = app.state.full
        jobs = store.status()
        return {"llm_ready": app.state.llm.ready, "model": "Qwen3.5-4B",
                "embedding": store.encoder.metadata["model_id"],
                "jobs": [job for job in jobs if job["kind"] != "b_t8"],
                "b_t8_jobs": [job for job in jobs if job["kind"] == "b_t8"],
                "default_gallery": "gallery_all" if full else "gallery_dev",
                "videos": len(full), "vectors": sum(len(engine.items) for engine, _ in (full or store.catalog).values())}

    def enqueue(kind, key, name):
        try:
            app.state.store.submit(kind, key, name)
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        return {"id": key}

    @app.post("/api/events/demo", status_code=202)
    def demo():
        return enqueue("demo", DEMO_KEY, DEMO_NAME)

    @app.post("/api/events/handoff/{batch}", status_code=202)
    def handoff(batch: str, version: Literal["original", "b_t8"] = "original"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", batch):
            raise HTTPException(422, "배치 이름이 올바르지 않습니다.")
        root = within(app.state.store.root / "inbox", batch)
        if not root.is_dir():
            raise HTTPException(404, "인계 폴더가 없습니다.")
        if version == "b_t8":
            return enqueue("b_t8", "t8-" + batch, batch)
        return enqueue("handoff", "b-" + batch, batch)

    @app.post("/api/events/clip", status_code=202)
    async def clip(request: Request, name: str = "video.mp4"):
        folder = app.state.store.root / "uploads"
        try:
            free_bytes = shutil.disk_usage(folder).free
        except OSError:
            free_bytes = MIN_FREE_DISK_BYTES
        if free_bytes < MIN_FREE_DISK_BYTES:
            raise HTTPException(507, "PC 저장 공간이 부족합니다. 오래된 영상을 삭제한 뒤 다시 시도해 주세요.")
        digest, size = hashlib.sha256(), 0
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with path.open("wb") as output:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > max_clip_bytes:
                        limit_label = (f"{max_clip_mib // 1024} GiB"
                                       if max_clip_mib >= 1024 and max_clip_mib % 1024 == 0
                                       else f"{max_clip_mib} MiB")
                        raise HTTPException(413, f"영상 파일은 최대 {limit_label}입니다.")
                    digest.update(chunk)
                    try:
                        output.write(chunk)
                    except OSError as exc:
                        if exc.errno == errno.ENOSPC:
                            raise HTTPException(507, "PC 저장 공간이 부족합니다. 오래된 영상을 삭제한 뒤 다시 시도해 주세요.") from exc
                        raise
            if not size:
                raise HTTPException(422, "빈 영상입니다.")
            key = digest.hexdigest()
            target = folder / key
            if not target.exists():
                os.replace(path, target)
            return enqueue("clip", key, Path(name).name[:160] or "video.mp4")
        finally:
            path.unlink(missing_ok=True)

    @app.delete("/api/events/{key}")
    def delete_event(key: str):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", key):
            raise HTTPException(422, "올바르지 않은 영상 ID입니다.")
        try:
            removed = app.state.store.delete(key)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not removed:
            raise HTTPException(404, "등록되지 않은 영상입니다.")
        return {"deleted": key}

    def retrieve(query, image=None):
        started = time.perf_counter()
        store = app.state.store
        gallery = query.gallery_id or ("gallery_all" if app.state.full else "gallery_dev")
        if gallery == "gallery_all" and app.state.full:
            catalog = app.state.full
        elif gallery == "gallery_dev":
            catalog = store.catalog
        else:
            raise HTTPException(404, "등록되지 않은 데이터셋입니다.")
        if not catalog:
            raise HTTPException(409, "먼저 영상을 등록하고 검색 가능 상태를 확인하세요.")
        allowed = set(query.video_ids or [])
        if allowed - {v for engine, _ in catalog.values() for v in engine.video_ids}:
            raise HTTPException(404, "등록되지 않은 영상 ID입니다.")
        text = query.text.strip()
        if not text:
            raise HTTPException(422, "질문을 입력하세요.")
        if query.search_version == "b_t8":
            requested = {(vid, sha) for engine, _ in catalog.values() for vid, sha in engine.index["sources"].items()
                         if not allowed or vid in allowed}
            improved = store.b_t8
            ready = {(vid, sha) for engine, _ in improved.values() for vid, sha in engine.index["sources"].items()}
            if not requested or not requested <= ready:
                raise HTTPException(409, "선택한 영상에 맞는 B 객체 개선(T8) 인계가 준비되지 않았습니다.")
            allowed = {vid for vid, _ in requested}
            catalog = {key: (engine, media) for key, (engine, media) in improved.items()
                       if requested.intersection(engine.index["sources"].items())}
        if query.search_version == "pixel" and query.representation == "object":
            raise HTTPException(422, "픽셀 버전은 전체 장면으로 검색하세요.")

        def reply(results, total, index_stats):
            version = hashlib.sha256((query.search_version + ":" + "".join(sorted(catalog))).encode()).hexdigest()[:10]
            elapsed = round((time.perf_counter() - started) * 1000)
            return dict(request_id=uuid4().hex[:10], index_version=version, total_candidates=total,
                        score_type="cosine", results=results, latency_ms=elapsed, retrieval_ms=elapsed,
                        index_stats=index_stats)

        with store.encoder_lock:
            try:
                vector = (store.encoder.encode_text([text]) if image is None
                          else store.encoder.encode_image([image]))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            if query.search_version == "pixel":
                results, total, image_count = live_pixel.search(catalog, allowed, vector, args, store,
                                                                full=gallery == "gallery_all", limit=query.top_k)
                return reply(results, total, {"windows": total, "embeddings": image_count})
        results, total = [], 0
        scene_count, object_count, track_events = 0, 0, 0
        for key, (engine, media) in catalog.items():
            indexed = [r for r in engine.items if (not allowed or r["video_id"] in allowed)
                       and (query.search_version != "b_t8"
                            or (r["video_id"], engine.index["sources"][r["video_id"]]) in requested)]
            scenes = sum(r["representation"] == "scene" for r in indexed)
            scene_count += scenes
            object_count += len(indexed) - scenes
            if query.search_version == "b_t8":
                track_events += json.loads((engine.root.parent / "counts.json").read_text(encoding="utf-8"))[0]
            candidates = [r for r in indexed if query.representation in ("combined", r["representation"])]
            total += len(candidates)
            lookup = {r["item_id"]: r for r in candidates}
            for hit in engine.ranked_frames(vector, candidates, query.top_k, text_search=image is None):
                r = lookup[hit["item_id"]]
                base = f"/media/{key}/{r['vector_row']}"
                stamp = hit["timestamp_ms"]
                results.append(dict(**hit, track_uid=r["track_uid"], width=r["width"], height=r["height"],
                                    source_sha256=engine.index["sources"][r["video_id"]],
                                    display_name=media[r["video_id"]][2],
                                    representative_ms=stamp, start_ms=stamp,
                                    end_ms=min(stamp + 2000, media[r["video_id"]][1]),
                                    thumbnail_url=base + "/frame", video_url=base + "/video",
                                    event_ids=r["event_ids"], reasons=r["reasons"]))
        results.sort(key=lambda r: (-r["ranking_score"], r["video_id"], r["frame_index"], r["thumbnail_url"]))
        unique = {}
        for row in results:
            frame = (row["source_sha256"], row["frame_index"], row["playback_time_ms"])
            unique.setdefault(frame, row)
            if len(unique) == query.top_k:
                break
        results = list(unique.values())
        for rank, row in enumerate(results, 1):
            row["rank"] = rank
        stats = {"scene_embeddings": scene_count, "object_embeddings": object_count,
                 "embeddings": scene_count + object_count}
        if query.search_version == "b_t8":
            stats["track_events"] = track_events
        return reply(results, total, stats)

    @app.post("/search")
    def search(query: Search, retrieval_only: bool = False):
        started = time.perf_counter()
        reply = retrieve(query)
        if retrieval_only:
            return reply
        if not reply["results"]:
            return dict(reply, answer="해당 조건에 맞는 검색 후보가 없습니다.", llm_status="skipped_empty")
        evidence = [{"순위": r["rank"], "프레임": r["frame_index"],
                     "재생_초": r["playback_time_ms"]/1000}
                    for r in reply["results"][:5]]
        with generation:
            try:
                answer = app.state.llm.chat(query.text, [t.model_dump() for t in query.history], evidence)
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                raise HTTPException(503, "Qwen 답변 생성에 실패했습니다. 다시 질문해 주세요.") from exc
        reply.update(answer=answer, llm_status="generated", latency_ms=round((time.perf_counter()-started)*1000))
        return reply

    @app.post("/search/image")
    def search_image(image: UploadFile = File(), gallery_id: str | None = Form(None),
                     top_k: int = Form(3, ge=1, le=50), representation: str = Form("combined"),
                     video_ids: str = Form("[]"), search_version: SearchVersion = Form("original")):
        raw = image.file.read(5000001)
        if len(raw) > 5000000:
            raise HTTPException(413, "이미지는 최대 5 MB입니다.")
        try:
            query = Search(text="이미지", top_k=top_k, gallery_id=gallery_id,
                           video_ids=json.loads(video_ids), representation=representation,
                           search_version=search_version)
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in ("JPEG", "PNG", "WEBP") or min(im.size) < 32 or im.width * im.height > 16000000:
                    raise ValueError("이미지 규격을 확인하세요.")
                return retrieve(query, im.convert("RGB"))
        except (ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise HTTPException(422, "이미지 또는 검색 조건이 올바르지 않습니다.") from exc

    @app.get("/media/{key}/{index}/clip")
    def media_clip(key: str, index: int, start_ms: int | None = None, end_ms: int | None = None, pad_sec: float = 10.0):
        shard = app.state.full.get(key) or app.state.store.catalog.get(key) or app.state.store.b_t8.get(key)
        if not shard or not 0 <= index < len(shard[0].items):
            raise HTTPException(404)
        engine, videos = shard
        row = engine.items[index]
        path, duration_ms, display_name = videos[row["video_id"]]
        if key in app.state.full:
            path = playback_file(path, engine.root.parent)
        pad = max(1.0, min(60.0, float(pad_sec)))
        center_s = max(0.0, row["timestamp_ms"] / 1000.0)
        start_s = max(0.0, (start_ms / 1000.0) if start_ms is not None else (center_s - pad))
        end_s = (end_ms / 1000.0) if end_ms is not None else (center_s + pad)
        if duration_ms:
            end_s = min(end_s, duration_ms / 1000.0)
        if end_s <= start_s:
            end_s = start_s + 2.0
        if end_s - start_s > MAX_EXPORT_CLIP_SECONDS:
            end_s = start_s + MAX_EXPORT_CLIP_SECONDS
        try:
            out_path = _extract_clip_mp4(path, start_s, end_s)
        except Exception as exc:
            raise HTTPException(500, f"구간 영상 추출에 실패했습니다: {exc}") from exc
        stem = re.sub(r'[\\/:*?"<>|]+', "_", Path(display_name).stem)[:80] or "cctv"
        mm, ss = divmod(int(start_s), 60)
        hh, mm = divmod(mm, 60)
        stamp = f"{hh:02d}-{mm:02d}-{ss:02d}" if hh else f"{mm:02d}-{ss:02d}"
        return FileResponse(
            out_path,
            media_type="video/mp4",
            filename=f"{stem}_{stamp}_clip.mp4",
            background=BackgroundTask(out_path.unlink, missing_ok=True),
        )

    @app.get("/media/{key}/{index}/{kind}")
    def media(key: str, index: int, kind: Literal["frame", "video"]):
        shard = app.state.full.get(key) or app.state.store.catalog.get(key) or app.state.store.b_t8.get(key)
        if not shard or not 0 <= index < len(shard[0].items):
            raise HTTPException(404)
        engine, videos = shard
        row = engine.items[index]
        if kind == "frame":
            return FileResponse(within(engine.root, row["full_frame_path"]), media_type="image/png")
        path = videos[row["video_id"]][0]
        if key in app.state.full:
            path = playback_file(path, engine.root.parent)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "video/mp4")

    @app.get("/media/pixel/{key}/{frame_index}/thumbnail")
    def pixel_thumbnail(key: str, frame_index: int):
        if not re.fullmatch(r"[0-9a-f]{64}", key) or frame_index < 0:
            raise HTTPException(404)
        path = within(app.state.store.root / "pixel-cache", f"{key}/thumbnails/{frame_index}.png")
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/ui/config.js")
    def ui_config():
        script = (UI_ROOT / "config.js").read_text(encoding="utf-8")
        script += "\nwindow.UI_CONFIG.search_versions = true;"
        script += f"\nwindow.UI_CONFIG.clip_max_bytes = {max_clip_bytes};"
        script += f"\nwindow.UI_CONFIG.clip_max_seconds = {MAX_CLIP_SECONDS};"
        if app.state.full:
            script += '\nwindow.UI_CONFIG.default_gallery = "gallery_all";'
        return Response(script, media_type="application/javascript", headers={"Cache-Control": "no-cache"})

    app.mount("/ui", StaticFiles(directory=UI_ROOT, html=True), name="ui")
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--llm-port", type=int, default=8781)
    parser.add_argument("--store", type=Path, help="기존 이벤트 저장소 전용 모드")
    add_full_options(parser)
    parser.add_argument("--embedding-config", type=Path, default=ROOT / "configs/embedding/embedding.siglip2.yaml")
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--max-clip-mib", type=int, default=DEFAULT_MAX_CLIP_MIB, help="단일 업로드 영상 최대 크기(MiB)")
    args = parser.parse_args()
    args.full = args.store is None
    args.store = args.store or ROOT / "runs/live"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        server = uvicorn.Server(uvicorn.Config(create_app(args), timeout_keep_alive=5))
        server.run(sockets=[sock])
