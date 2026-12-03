(() => {
  "use strict";
  const C = window.UI_CONFIG;
  const $ = (id) => document.getElementById(id);
  const el = {
    form: $("form"), gallery: $("gallery"), videoSelect: $("videoSelect"), videoIds: $("videoIds"),
    versionGroup: $("searchVersions"), compare: $("compare"), comparison: $("comparison"),
    tabText: $("tabText"), tabImage: $("tabImage"),
    textBox: $("textBox"), text: $("text"), textCount: $("textCount"),
    imageBox: $("imageBox"), image: $("image"), imagePreview: $("imagePreview"), dropImage: $("dropImage"),
    representation: $("representation"), topK: $("topK"), submit: $("submit"), submitImage: $("submitImage"),
    examples: $("examples"), examplesWrap: $("examplesWrap"),
    status: $("status"), meta: $("meta"), count: $("count"), assistant: $("assistant"), intro: $("intro"),
    results: $("results"), playerPanel: $("playerPanel"), nowPlaying: $("nowPlaying"),
    stage: $("stage"), video: $("video"), overlay: $("overlay"), stageEmpty: $("stageEmpty"), stageHint: $("stageHint"),
    back10: $("back10"), back1: $("back1"), fwd1: $("fwd1"), fwd10: $("fwd10"),
    jumpHit: $("jumpHit"), playSegment: $("playSegment"), saveMoment: $("saveMoment"), snapshot: $("snapshot"), exportClip: $("exportClip"),
    mockFile: $("mockFile"), mockVideo: $("mockVideo"), info: $("info"), modeBadge: $("modeBadge"),
    trayList: $("trayList"), trayEmpty: $("trayEmpty"), trayCount: $("trayCount"), trayMsg: $("trayMsg"),
    copySummary: $("copySummary"), downloadCsv: $("downloadCsv"), clearTray: $("clearTray"),
  };
  const transport = [el.back10, el.back1, el.fwd1, el.fwd10, el.jumpHit, el.playSegment, el.saveMoment, el.snapshot, el.exportClip].filter(Boolean);

  let mode = "text";          // "text" | "image"
  let reqCounter = 0;         // 가장 최근 요청만 화면에 반영
  let current = null;         // 선택된 결과 {video_id, video_url, representative_ms, source_offset_ms, ...}
  let stopAt = null;          // 구간 재생 종료 시각(초)
  let measuring = false;      // 대표 시각으로 seek한 경우에만 오차를 잰다
  let mockVideoUrl = C.mock_video_url;
  let lastSeekErrorMs = null;
  let lastResults = [];
  let searchVersion = "original";
  let priorRepresentation = "combined";
  const versionButtons = [...el.versionGroup.querySelectorAll("button[data-version]")];
  const turns = [];

  // ---------- 공통 도우미 ----------
  const clock = (ms) => {
    const s = Math.floor(Math.max(0, Math.round(ms)) / 1000), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60);
    const p = (n) => String(n).padStart(2, "0");
    return h ? `${h}:${p(m)}:${p(s % 60)}` : `${p(m)}:${p(s % 60)}`;
  };
  const offsetOf = (r) => Number(r.source_offset_ms) || 0;
  const playMs = (r) => r.representative_ms - offsetOf(r);          // 영상 파일 안의 재생 시각(ms)
  const url = (u) => (!u ? "" : /^(https?:|blob:|data:)/.test(u) || C.mock ? u : C.apiBase + u);
  // 행 종류: 통합 앱은 행마다 representation(object/scene, #14에서 필수로 합의), D 트랙 행은 item_representation.
  const kindOf = (r) => {
    const k = r.representation || r.item_representation;
    return k === "object" || (!k && r.bbox) ? "사람·물체" : "전체 장면";
  };
  const nameOf = (r) => r.display_name || r.video_id;
  const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function setStatus(kind, msg) { el.status.className = kind; el.status.textContent = msg; }
  const ERR_KO = {
    INVALID_INPUT: "입력값이 올바르지 않습니다.",
    TEXT_TOO_LONG: "검색어가 500자를 넘었습니다.",
    IMAGE_TOO_LARGE: "이미지가 너무 큽니다(5MB 이하).",
    INVALID_IMAGE: "이미지를 읽을 수 없습니다. JPEG 또는 PNG를 사용하세요.",
    UNKNOWN_VIDEO: "존재하지 않는 영상 ID가 있습니다.",
    UNKNOWN_GALLERY: "존재하지 않는 영상 묶음입니다.",
    UNKNOWN_MEDIA: "요청한 이미지·영상 파일을 찾을 수 없습니다.",
    INDEX_NOT_READY: "검색 서버가 아직 준비되지 않았습니다. 잠시 후 다시 시도하세요.",
    INTERNAL_ERROR: "서버 내부 오류가 발생했습니다.",
  };

  // 오류 문구 (#14 합의): 공통 형식 {request_id, error: {code, message}}.
  // 코드표에 있는 코드는 한국어 문구, 없는 코드는 서버 message를 보여 준다.
  // 통합 앱의 이전 형식 {detail: "문자열"} 과 FastAPI 입력 검증 {detail: [{msg}]} 도 읽는다.
  function errorText(body) {
    const err = (body && body.error) || {}, detail = body && body.detail;
    if (err.code && ERR_KO[err.code]) return ERR_KO[err.code];
    if (typeof err.message === "string" && err.message) return err.message;
    if (typeof detail === "string" && detail) return detail;
    if (Array.isArray(detail) && detail.length)
      return "입력값이 올바르지 않습니다: " + detail.map((d) => (d && d.msg) || String(d)).join(" / ");
    return "오류가 발생했습니다.";
  }

  el.modeBadge.textContent = C.mock ? "예시 화면 (가짜 응답)" : "";
  el.modeBadge.classList.toggle("warn", !!C.mock);
  el.mockFile.hidden = !C.mock;

  // ---------- 예시 질문 ----------
  (C.examples || []).forEach((q) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.textContent = q; b.setAttribute("role", "listitem");
    b.onclick = () => { setMode("text"); el.text.value = q; updateCount(); el.form.requestSubmit(); };
    el.examples.append(b);
  });
  el.examplesWrap.hidden = !el.examples.children.length;

  // ---------- 탭·입력 ----------
  function setMode(m) {
    mode = m;
    const t = m === "text";
    el.tabText.setAttribute("aria-selected", String(t));
    el.tabImage.setAttribute("aria-selected", String(!t));
    el.textBox.hidden = !t;
    el.imageBox.hidden = t;
    el.examplesWrap.hidden = !t || !el.examples.children.length;
  }
  el.tabText.onclick = () => { setMode("text"); el.text.focus(); };
  el.tabImage.onclick = () => setMode("image");
  function updateCount() {
    const n = el.text.value.trim().length;
    el.textCount.textContent = n >= 400 ? `${n}/${C.text_max_len}` : "";
  }
  el.text.addEventListener("input", updateCount);
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) { e.preventDefault(); setMode("text"); el.text.focus(); }
  });
  el.topK.value = String([3, 6, 12, 24].includes(C.top_k_default) ? C.top_k_default : 6);

  // ---------- 이미지 검사 및 자동 축소 ----------
  function readImageBitmap(file) {
    return new Promise((res, rej) => {
      const u = URL.createObjectURL(file), im = new Image();
      im.onload = () => res({ im, w: im.naturalWidth, h: im.naturalHeight, url: u });
      im.onerror = () => { URL.revokeObjectURL(u); rej(new Error("decode")); };
      im.src = u;
    });
  }
  async function downscaleToJpeg(im, w, h, maxSide = 2048) {
    const scale = Math.min(1, maxSide / Math.max(w, h));
    const tw = Math.max(32, Math.round(w * scale)), th = Math.max(32, Math.round(h * scale));
    const c = document.createElement("canvas");
    c.width = tw; c.height = th;
    c.getContext("2d").drawImage(im, 0, 0, tw, th);
    const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.9));
    if (!blob) throw new Error("encode");
    return new File([blob], "photo.jpg", { type: "image/jpeg" });
  }
  async function checkImage(file) {
    if (!file) return "사진을 선택하세요.";
    if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return "JPEG, PNG 또는 WebP 사진만 사용할 수 있습니다.";
    let d;
    try { d = await readImageBitmap(file); } catch { return "사진을 읽을 수 없습니다(손상된 파일)."; }
    if (d.w < C.image_min_side_px || d.h < C.image_min_side_px) {
      URL.revokeObjectURL(d.url);
      return `사진은 가로·세로 ${C.image_min_side_px}px 이상이어야 합니다. (현재 ${d.w}×${d.h})`;
    }
    let uploadFile = file;
    if (file.size > C.image_max_bytes || d.w * d.h > C.image_max_pixels || file.type === "image/webp") {
      try {
        uploadFile = await downscaleToJpeg(d.im, d.w, d.h);
      } catch {
        URL.revokeObjectURL(d.url);
        return "고화질 사진을 변환하지 못했습니다. 다른 사진을 선택해 주세요.";
      }
      if (uploadFile.size > C.image_max_bytes) {
        try { uploadFile = await downscaleToJpeg(d.im, d.w, d.h, 1280); } catch {}
      }
      if (uploadFile.size > C.image_max_bytes) {
        URL.revokeObjectURL(d.url);
        return "사진이 너무 큽니다(5MB 이하로 줄여 주세요).";
      }
    }
    return { url: d.url, file: uploadFile };
  }
  async function previewImage() {
    el.imagePreview.hidden = true;
    const f = el.image.files[0];
    if (!f) return;
    const r = await checkImage(f);
    if (typeof r === "string") { setStatus("error", r); return; }
    el.imagePreview.src = r.url; el.imagePreview.hidden = false;
    setStatus("", "");
  }
  el.image.onchange = previewImage;
  ["dragenter", "dragover"].forEach((ev) => el.dropImage.addEventListener(ev, (e) => { e.preventDefault(); el.dropImage.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => el.dropImage.addEventListener(ev, () => el.dropImage.classList.remove("over")));
  el.dropImage.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) { el.image.files = e.dataTransfer.files; previewImage(); }
  });

  // ---------- 요청 ----------
  function parseVideoIds() {
    const s = el.videoIds.value.trim();
    if (s) return s.split(/[\s,]+/).filter(Boolean);
    const picked = el.videoSelect && el.videoSelect.value ? el.videoSelect.value.trim() : "";
    return picked ? [picked] : undefined;       // 생략 = 전체 gallery
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function mockFetch(text) {
    const t = (text || "").toLowerCase();
    await sleep(t.includes("slow") ? 3000 : C.mock_delay_ms);
    const errs = { "404": [404, "UNKNOWN_VIDEO"], "422": [422, "INVALID_INPUT"], "503": [503, "INDEX_NOT_READY"] };
    for (const k in errs) if (t.includes(k))
      return { status: errs[k][0], body: { request_id: "reqE", error: { code: errs[k][1], message: "mock error" } } };
    const r = await fetch(t.includes("empty") ? "mock/search_empty.json" : "mock/search_ok.json");
    return { status: 200, body: await r.json() };
  }

  async function realFetch(payload, file, retrievalOnly = false) {
    let r;
    if (payload.modality === "text") {
      r = await fetch(C.apiBase + "/search" + (retrievalOnly ? "?retrieval_only=true" : ""), {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
    } else {
      const fd = new FormData();
      fd.append("image", file);
      fd.append("gallery_id", payload.gallery_id);
      fd.append("top_k", String(payload.top_k));
      fd.append("representation", payload.representation);
      fd.append("search_version", payload.search_version || "original");
      if (payload.video_ids) fd.append("video_ids", JSON.stringify(payload.video_ids));
      r = await fetch(C.apiBase + "/search/image", { method: "POST", body: fd });
    }
    let body = null;
    try { body = await r.json(); } catch { /* 본문이 JSON이 아님 */ }
    return { status: r.status, body };
  }

  function busy(on) { el.submit.disabled = el.submitImage.disabled = el.compare.disabled = on; }

  function chooseVersion(version) {
    const pixel = version === "pixel";
    if (pixel && !el.representation.disabled) {
      priorRepresentation = el.representation.value;
      el.representation.value = "scene";
    } else if (!pixel && el.representation.disabled) {
      el.representation.value = priorRepresentation;
    }
    searchVersion = version;
    el.representation.disabled = pixel;
    for (const button of versionButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.version === version));
    }
    turns.length = 0;
    el.assistant.hidden = true;
    el.count.textContent = "";
    if (current) resetStage();
  }

  if (C.search_versions) {
    el.versionGroup.hidden = el.compare.hidden = false;
    for (const button of versionButtons) button.onclick = () => {
      if (searchVersion === button.dataset.version) return;
      reqCounter += 1;
      busy(false);
      chooseVersion(button.dataset.version);
      el.comparison.hidden = true;
      el.results.replaceChildren();
      el.meta.textContent = "";
      setStatus("", "");
    };
  }

  function describeIndex(stats) {
    if (stats.windows !== undefined) return `4초 구간 ${stats.windows} · 임베딩 ${stats.embeddings}`;
    const tracks = stats.track_events === undefined ? "" : `트랙 이벤트 ${stats.track_events} · `;
    const objects = stats.object_embeddings ? ` · 객체 ${stats.object_embeddings}` : "";
    return `${tracks}임베딩 ${stats.embeddings} (장면 ${stats.scene_embeddings}${objects})`;
  }

  async function compareVersions(payload, file, request) {
    const rows = [];
    for (const button of versionButtons) {
      const version = button.dataset.version;
      const label = button.textContent;
      setStatus("loading", `${label} 검색 중…`);
      const result = await realFetch({...payload, search_version: version, representation: "combined"}, file, true);
      if (request !== reqCounter) return;
      rows.push({version, label, ...result});
    }
    const body = el.comparison.tBodies[0];
    body.replaceChildren();
    for (const {version, label, status, body: result} of rows) {
      const row = body.insertRow();
      const versionCell = row.insertCell();
      versionCell.textContent = label;
      if (status !== 200 || !result) {
        const message = row.insertCell();
        message.colSpan = 3;
        message.textContent = typeof result?.detail === "string" ? result.detail : `검색 실패 (HTTP ${status})`;
        continue;
      }
      if (result.index_stats) {
        const summary = document.createElement("small");
        summary.textContent = describeIndex(result.index_stats);
        versionCell.append(summary);
      }
      row.insertCell().textContent = result.total_candidates;
      row.insertCell().textContent = `${result.retrieval_ms} ms`;
      const view = document.createElement("button");
      view.type = "button";
      view.textContent = `${result.results.length}건 보기`;
      view.disabled = result.results.length === 0;
      view.onclick = () => {
        chooseVersion(version);
        render(result);
      };
      row.insertCell().append(view);
    }
    el.comparison.hidden = false;
    setStatus("ok", "버전 비교 완료");
  }

  function showSkeleton(n) {
    el.intro.hidden = true; el.assistant.hidden = true;
    el.count.textContent = ""; el.meta.textContent = "";
    el.results.replaceChildren(...Array.from({ length: Math.min(n, 3) }, () => {
      const li = document.createElement("li");
      li.className = "card skel";
      li.innerHTML = '<div class="thumb"></div><div class="body"><div class="line" style="width:70%"></div><div class="line" style="width:45%"></div></div>';
      return li;
    }));
  }

  el.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const my = ++reqCounter;
    const comparing = C.search_versions && e.submitter === el.compare;
    const topK = Number(el.topK.value);
    if (!Number.isInteger(topK) || topK < 1 || topK > C.top_k_max)
      return setStatus("error", `후보 수는 1~${C.top_k_max} 사이여야 합니다.`);
    const payload = { modality: mode, gallery_id: el.gallery.value, top_k: topK, representation: el.representation.value };
    if (C.search_versions) payload.search_version = searchVersion;
    const vids = parseVideoIds();
    if (vids) payload.video_ids = vids;
    let file = null, text = "";
    if (mode === "text") {
      text = el.text.value.trim();
      if (text.length < 1) { el.text.focus(); return setStatus("error", "찾고 싶은 장면을 입력하세요."); }
      if (text.length > C.text_max_len) return setStatus("error", `검색어는 ${C.text_max_len}자 이하여야 합니다. (현재 ${text.length}자)`);
      payload.text = text;
      payload.history = turns.slice(-4);
    } else {
      file = el.image.files[0];
      const r = await checkImage(file);
      if (typeof r === "string") return setStatus("error", r);
      if (my !== reqCounter) return;
      file = r.file || file;
    }

    el.comparison.hidden = true;
    resetStage();
    showSkeleton(topK);
    busy(true);
    setStatus("loading", "영상에서 비슷한 장면을 찾는 중…");
    let res;
    try {
      if (comparing) await compareVersions(payload, file, my);
      else res = C.mock ? await mockFetch(text) : await realFetch(payload, file);
    } catch {
      if (my !== reqCounter) return;
      busy(false); el.results.replaceChildren(); el.intro.hidden = false;
      return setStatus("error", "서버에 연결할 수 없습니다. 검색 서버가 켜져 있는지 확인하세요.");
    }
    if (my !== reqCounter) return;               // 오래된 응답 버림
    busy(false);

    if (comparing) { el.results.replaceChildren(); return; }
    if (res.status !== 200) {
      const err = (res.body && res.body.error) || {};
      const rid = res.body && res.body.request_id;
      el.results.replaceChildren(); el.intro.hidden = false;
      return setStatus("error", `${errorText(res.body)} (HTTP ${res.status}${err.code ? ", " + err.code : ""}${rid ? ", " + rid : ""})`);
    }
    if (res.body.answer && mode === "text") {
      turns.push({ role: "user", content: text.slice(0, 1200) });
      if (res.body.llm_status === "generated") turns.push({ role: "assistant", content: res.body.answer.slice(0, 1200) });
      if (!C.search_versions) el.text.value = "";
      updateCount();
    }
    render(res.body);
  });

  // ---------- 결과 ----------
  function resetStage() {
    current = null; stopAt = null; measuring = false; lastSeekErrorMs = null;
    el.video.pause();
    el.video.onloadedmetadata = null; el.video.onerror = null;
    el.video.removeAttribute("src"); el.video.load();
    el.stageEmpty.textContent = "후보를 선택하면 원본 영상이 그 시각으로 이동합니다.";
    el.stageEmpty.hidden = false;
    transport.forEach((b) => { b.disabled = true; });
    el.info.replaceChildren();
    el.nowPlaying.textContent = "";
    window.__lastBox = null;
    drawBox();
  }

  function thumbBox(r) {
    if (!r.bbox || !r.width || !r.height) return null;
    const [x1, y1, x2, y2] = r.bbox, b = document.createElement("span");
    b.className = "box";
    Object.assign(b.style, { left: x1 / r.width * 100 + "%", top: y1 / r.height * 100 + "%",
      width: (x2 - x1) / r.width * 100 + "%", height: (y2 - y1) / r.height * 100 + "%" });
    return b;
  }

  function makeThumb(r, parts) {
    const t = document.createElement("div");
    t.className = "thumb";
    if (r.width && r.height) t.style.aspectRatio = `${r.width}/${r.height}`;
    const ph = document.createElement("span");
    ph.className = "ph"; ph.textContent = "미리보기 없음";
    t.append(ph);
    const src = url(r.thumbnail_url);
    if (src) {
      const im = document.createElement("img");
      im.alt = ""; im.loading = "lazy"; im.src = src;
      im.onerror = () => im.remove();
      im.onload = () => ph.remove();
      t.append(im);
    }
    const bx = thumbBox(r);
    if (bx) t.append(bx);
    (parts || []).forEach((p) => t.append(p));
    return t;
  }
  const badge = (cls, text) => { const s = document.createElement("span"); s.className = cls; s.textContent = text; return s; };

  function render(b) {
    resetStage();
    el.results.replaceChildren();
    el.intro.hidden = true;
    document.body.classList.add("searched");   // 첫 검색 뒤에는 안내 문구를 접어 결과와 영상이 먼저 보이게 한다
    lastResults = b.results || [];
    el.meta.textContent = `전체 후보 ${b.total_candidates}개 중 상위 ${lastResults.length}건 · ${(b.latency_ms / 1000).toFixed(1)}초`;
    el.meta.title = `request ${b.request_id} · index ${b.index_version}`;
    el.count.textContent = lastResults.length ? `(${lastResults.length}건)` : "";
    const say = b.llm_status === "generated" && b.answer;
    el.assistant.hidden = !say; if (say) el.assistant.textContent = b.answer;
    if (!lastResults.length) {
      setStatus("empty", "조건에 맞는 장면을 찾지 못했습니다. 옷 색, 들고 있는 물건, 행동처럼 눈에 보이는 특징으로 다시 설명해 보세요.");
      el.intro.hidden = false;
      return;
    }
    setStatus("ok", `비슷한 장면 후보 ${lastResults.length}건을 찾았습니다. 눌러서 원본 영상을 확인하세요.`);
    lastResults.forEach((r) => {
      const li = document.createElement("li");
      li.className = "card"; li.tabIndex = 0; li.setAttribute("aria-selected", "false");
      li.append(makeThumb(r, [badge("rank", "후보 " + r.rank), badge("time", clock(playMs(r)))]));
      const body = document.createElement("div");
      body.className = "body";
      const t1 = document.createElement("div"); t1.className = "title"; t1.textContent = nameOf(r);
      const t2 = document.createElement("div"); t2.className = "sub";
      t2.textContent = `${clock(playMs(r))} 부근 · ${kindOf(r)}`;
      body.append(t1, t2);
      const save = document.createElement("button");
      save.type = "button"; save.className = "save"; save.title = "확인한 장면에 담기";
      save.setAttribute("aria-label", `후보 ${r.rank} 확인한 장면에 담기`);
      save.innerHTML = '<svg aria-hidden="true"><use href="#i-bookmark"/></svg>';
      save.setAttribute("aria-pressed", String(tray.has(keyOf(r, playMs(r)))));
      save.onclick = (ev) => { ev.stopPropagation(); toggleSaved(r, playMs(r), save); };
      li.append(body, save);
      const pick = () => {
        [...el.results.children].forEach((x) => x.setAttribute("aria-selected", "false"));
        li.setAttribute("aria-selected", "true");
        select(r, true);
      };
      li.onclick = pick;
      li.onkeydown = (ev) => { if (ev.target === li && (ev.key === "Enter" || ev.key === " ")) { ev.preventDefault(); pick(); } };
      el.results.append(li);
      if (r.rank === 1) queueMicrotask(() => { li.setAttribute("aria-selected", "true"); select(r, false); });
    });
  }

  // ---------- 원본 재생 ----------
  function videoSrc(r) { return C.mock ? (r.video_url && /^(blob:|https?:)/.test(r.video_url) ? r.video_url : mockVideoUrl) : url(r.video_url); }

  function select(r, scroll) {
    current = r; stopAt = null; lastSeekErrorMs = null;
    el.stageEmpty.hidden = true;
    transport.forEach((b) => { b.disabled = false; });
    el.nowPlaying.textContent = `${nameOf(r)} · ${clock(playMs(r))}`;
    const src = videoSrc(r);
    if (C.mock && !src) { showStageMsg("아래 [로컬 영상 선택]으로 mp4 파일을 고르면 재생됩니다. (예시 화면에는 영상이 없습니다)"); drawBox(); showInfo(r); return; }
    el.video.onloadedmetadata = () => seekTo(r);
    el.video.onerror = () => {
      const e = el.video.error, code = e ? ` (오류 코드 ${e.code}${e.code === 4 ? ": 형식·코덱 미지원" : ""})` : "";
      showStageMsg((C.mock ? "이 영상은 브라우저에서 재생할 수 없습니다. H.264 mp4로 변환해서 다시 고르세요."
        : "원본 영상을 불러오지 못했습니다.") + code);
    };
    if (el.video.getAttribute("src") === src && el.video.readyState >= 1) seekTo(r);
    else el.video.src = src;
    drawBox(); showInfo(r);
    if (scroll && window.matchMedia("(max-width: 1000px)").matches)
      el.playerPanel.scrollIntoView({ block: "start", behavior: reduceMotion() ? "auto" : "smooth" });
  }

  function showStageMsg(m) { el.stageEmpty.textContent = m; el.stageEmpty.hidden = false; }
  function seekTo(r) {
    measuring = true;
    el.video.currentTime = Math.max(0, playMs(r) / 1000);
  }
  el.video.addEventListener("seeked", () => {
    drawBox();
    if (!current || !measuring) return;
    measuring = false;
    lastSeekErrorMs = Math.round(Math.abs(el.video.currentTime * 1000 - playMs(current)));
    showInfo(current);
  });
  ["timeupdate", "seeking"].forEach((ev) => el.video.addEventListener(ev, drawBox));

  function nudge(sec) {
    if (!current) return;
    measuring = false;
    const d = Number.isFinite(el.video.duration) ? el.video.duration : Infinity;
    el.video.currentTime = Math.min(Math.max(0, el.video.currentTime + sec), d);
  }
  el.back10.onclick = () => nudge(-10); el.back1.onclick = () => nudge(-1);
  el.fwd1.onclick = () => nudge(1); el.fwd10.onclick = () => nudge(10);
  el.jumpHit.onclick = () => { if (current) { stopAt = null; seekTo(current); } };
  el.playSegment.onclick = () => {
    if (!current) return;
    measuring = false;
    const start = current.start_ms != null ? current.start_ms - offsetOf(current) : playMs(current);
    const end = current.end_ms != null ? current.end_ms - offsetOf(current) : start + 2000;
    el.video.currentTime = Math.max(0, start / 1000);
    stopAt = end / 1000;
    el.video.play();
  };
  // timeupdate는 약 250ms 간격이라 end_ms를 넘겨서 멈춘다. 프레임마다 확인해 오차를 줄인다.
  function watchStop() {
    if (stopAt === null) return;
    if (el.video.currentTime >= stopAt) { el.video.pause(); el.video.currentTime = stopAt; stopAt = null; return; }
    requestAnimationFrame(watchStop);
  }
  el.video.addEventListener("play", () => { if (stopAt !== null) requestAnimationFrame(watchStop); });
  el.video.addEventListener("ended", () => { stopAt = null; });

  el.mockVideo.onchange = () => {
    const f = el.mockVideo.files[0];
    if (!f) return;
    mockVideoUrl = URL.createObjectURL(f);
    if (current) select(current, false);
  };

  // ---------- 박스 그리기 ----------
  // object-fit: contain 이므로 scale = min(viewW/origW, viewH/origH), 남는 여백만큼 offset
  function boxTransform(r) {
    const vw = el.stage.clientWidth, vh = el.stage.clientHeight;
    const scale = Math.min(vw / r.width, vh / r.height);
    const ox = (vw - r.width * scale) / 2, oy = (vh - r.height * scale) / 2;
    const [x1, y1, x2, y2] = r.bbox;
    return { vw, vh, scale, ox, oy, x: ox + x1 * scale, y: oy + y1 * scale, w: (x2 - x1) * scale, h: (y2 - y1) * scale };
  }
  const boxShown = () => !!(current && current.bbox && current.width && current.height &&
    Math.abs(el.video.currentTime * 1000 - playMs(current)) <= C.box_visible_ms);
  function drawBox() {
    const cv = el.overlay, dpr = window.devicePixelRatio || 1;
    const vw = el.stage.clientWidth, vh = el.stage.clientHeight;
    if (cv.width !== Math.round(vw * dpr) || cv.height !== Math.round(vh * dpr)) { cv.width = Math.round(vw * dpr); cv.height = Math.round(vh * dpr); }
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, vw, vh);
    window.__lastBox = null;
    const hasBox = !!(current && current.bbox && current.width);
    el.stageHint.textContent = !current ? "" : !hasBox ? "이 후보는 장면 전체와 일치한 결과라 박스가 없습니다."
      : boxShown() ? "노란 박스는 검색에 걸린 사람·물체의 위치입니다."
      : `박스는 찾은 시각(${clock(playMs(current))}) 앞뒤 ${(C.box_visible_ms / 1000).toFixed(1)}초에만 표시됩니다.`;
    if (!boxShown()) return;
    const t = boxTransform(current);
    g.lineWidth = 3; g.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--box").trim() || "#ffb300";
    g.strokeRect(t.x, t.y, t.w, t.h);
    window.__lastBox = { x: t.x, y: t.y, w: t.w, h: t.h, scale: t.scale, ox: t.ox, oy: t.oy };
  }
  new ResizeObserver(drawBox).observe(el.stage);

  function showInfo(r) {
    const rows = [
      ["영상", nameOf(r)], ["video_id", r.video_id], ["track_uid", r.track_uid || "전체 장면"],
      ["순위 / 유사도", `${r.rank != null ? "#" + r.rank : "-"} / ${r.score != null ? Number(r.score).toFixed(4) : "-"}` +
        (Number.isFinite(r.ranking_score) && r.ranking_score !== r.score ? ` (순위 점수 ${r.ranking_score.toFixed(4)})` : "")],
      ["구간", `${r.start_ms}–${r.end_ms} ms`],
      ["대표 시각", `${r.representative_ms} ms (source_offset ${offsetOf(r)} ms)`],
      ["원본 영역", `${r.bbox ? r.bbox.join(", ") : "전체 장면"} / ${r.width}×${r.height}`],
    ];
    if (r.bbox && window.__lastBox) {
      const t = window.__lastBox;
      rows.push(["화면 박스", `x ${t.x.toFixed(1)}, y ${t.y.toFixed(1)}, ${t.w.toFixed(1)}×${t.h.toFixed(1)} (scale ${t.scale.toFixed(4)})`]);
    }
    el.info.replaceChildren();
    rows.forEach(([k, v]) => {
      const dt = document.createElement("dt"); dt.textContent = k;
      const dd = document.createElement("dd"); dd.textContent = v;
      el.info.append(dt, dd);
    });
    if (lastSeekErrorMs !== null) {
      const ok = lastSeekErrorMs <= C.seek_tolerance_ms;
      const dt = document.createElement("dt"); dt.textContent = "seek 오차";
      const dd = document.createElement("dd");
      dd.className = ok ? "pass" : "fail";
      dd.textContent = `${lastSeekErrorMs} ms ${ok ? "PASS" : "FAIL"} (허용 ${C.seek_tolerance_ms} ms)`;
      el.info.append(dt, dd);
    }
  }

  // ---------- 확인한 장면 (이 브라우저에만 저장) ----------
  const STORE_KEY = "cctv-ui:saved:v1", MAX_SAVED = 100;
  const tray = {
    items: [],
    load() { try { this.items = JSON.parse(localStorage.getItem(STORE_KEY) || "[]").filter((x) => x && x.id); } catch { this.items = []; } },
    persist() {
      try { localStorage.setItem(STORE_KEY, JSON.stringify(this.items)); return true; }
      catch { trayMsg("이 브라우저가 저장을 막고 있어, 새로고침하면 목록이 사라집니다."); return false; }
    },
    has(id) { return this.items.some((x) => x.id === id); },
  };
  const keyOf = (r, ms) => `${r.video_id}@${Math.round(ms)}`;
  function trayMsg(m) { el.trayMsg.textContent = m; }

  function toggleSaved(r, ms, button) {
    const id = keyOf(r, ms), i = tray.items.findIndex((x) => x.id === id);
    if (i >= 0) { tray.items.splice(i, 1); trayMsg("목록에서 뺐습니다."); }
    else {
      if (tray.items.length >= MAX_SAVED) return trayMsg(`최대 ${MAX_SAVED}개까지 저장할 수 있습니다.`);
      const near = r.bbox && Math.abs(ms - playMs(r)) <= C.box_visible_ms;
      tray.items.push({ id, video_id: r.video_id, name: nameOf(r), ms: Math.round(ms), note: "", at: Date.now(),
        video_url: r.video_url || "", thumb: r.thumbnail_url || "", w: r.width, h: r.height, bbox: near ? r.bbox : null });
      trayMsg("확인한 장면에 담았습니다. 메모를 적어 둘 수 있습니다.");
    }
    tray.persist(); renderTray(); syncSaveButtons();
    if (button) button.setAttribute("aria-pressed", String(tray.has(id)));
  }
  function syncSaveButtons() {
    [...el.results.children].forEach((li, i) => {
      const r = lastResults[i], b = li.querySelector(".save");
      if (r && b) b.setAttribute("aria-pressed", String(tray.has(keyOf(r, playMs(r)))));
    });
  }

  function renderTray() {
    const n = tray.items.length;
    el.trayCount.textContent = n ? `(${n}건)` : "";
    el.trayEmpty.hidden = n > 0;
    [el.copySummary, el.downloadCsv, el.clearTray].forEach((b) => { b.disabled = !n; });
    el.trayList.replaceChildren(...tray.items.map((s, idx) => {
      const li = document.createElement("li");
      li.className = "saved";
      const t = makeThumb({ thumbnail_url: s.thumb, width: s.w, height: s.h, bbox: s.bbox }, [badge("time", clock(s.ms))]);
      t.title = "이 장면 다시 보기"; t.tabIndex = 0; t.setAttribute("role", "button");
      const reopen = () => {
        const r = { video_id: s.video_id, display_name: s.name, video_url: s.video_url, thumbnail_url: s.thumb, width: s.w, height: s.h,
          bbox: s.bbox, representative_ms: s.ms, source_offset_ms: 0, start_ms: s.ms, end_ms: s.ms + 2000 };
        [...el.results.children].forEach((x) => x.setAttribute("aria-selected", "false"));
        select(r, true);
      };
      t.onclick = reopen;
      t.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); reopen(); } };
      const meta = document.createElement("div"); meta.className = "meta";
      const name = document.createElement("div"); name.className = "name"; name.textContent = `${idx + 1}. ${s.name}`;
      const when = document.createElement("div"); when.className = "when"; when.textContent = `영상 ${clock(s.ms)}`;
      const note = document.createElement("input");
      note.type = "text"; note.value = s.note || ""; note.placeholder = "메모 (예: 검은 모자, 출입문 쪽)"; note.maxLength = 120;
      note.setAttribute("aria-label", `${idx + 1}번 장면 메모`);
      note.oninput = () => { s.note = note.value; tray.persist(); };
      const row = document.createElement("div"); row.className = "row";
      const rm = document.createElement("button");
      rm.type = "button"; rm.className = "btn"; rm.textContent = "빼기";
      rm.onclick = () => { tray.items.splice(idx, 1); tray.persist(); renderTray(); syncSaveButtons(); };
      row.append(rm);
      meta.append(name, when, note, row);
      li.append(t, meta);
      return li;
    }));
  }

  function summaryText() {
    const d = new Date(), p = (n) => String(n).padStart(2, "0");
    const head = `CCTV 확인 장면 요약 (${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())} 작성)`;
    const lines = tray.items.map((s, i) => `${i + 1}. ${s.name} — 영상 ${clock(s.ms)}${s.note ? " — " + s.note : ""}`);
    return [head, ...lines, "", "※ 시각은 영상 파일 안의 재생 시간입니다. 실제 사건 여부는 원본 영상으로 확인하세요."].join("\n");
  }
  el.copySummary.onclick = async () => {
    const text = summaryText();
    try { await navigator.clipboard.writeText(text); trayMsg("요약을 복사했습니다."); }
    catch {
      const ta = document.createElement("textarea");
      ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0"; document.body.append(ta); ta.select();
      try { document.execCommand("copy"); trayMsg("요약을 복사했습니다."); } catch { trayMsg("복사하지 못했습니다. 브라우저 설정을 확인하세요."); }
      ta.remove();
    }
  };
  function download(name, blob) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  el.downloadCsv.onclick = () => {
    const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const rows = [["번호", "영상", "영상 내 시각", "시각(초)", "메모", "저장한 시각"].map(q).join(",")];
    tray.items.forEach((s, i) => rows.push([i + 1, s.name, clock(s.ms), (s.ms / 1000).toFixed(1), s.note, new Date(s.at).toLocaleString("ko-KR")].map(q).join(",")));
    download("cctv-확인장면.csv", new Blob(["﻿" + rows.join("\r\n")], { type: "text/csv;charset=utf-8" }));
    trayMsg("CSV를 저장했습니다.");
  };
  el.clearTray.onclick = () => {
    if (!confirm(`저장한 장면 ${tray.items.length}건을 모두 지울까요?`)) return;
    tray.items = []; tray.persist(); renderTray(); syncSaveButtons(); trayMsg("목록을 비웠습니다.");
  };

  el.saveMoment.onclick = () => {
    if (!current) return;
    toggleSaved(current, el.video.readyState >= 1 ? el.video.currentTime * 1000 : playMs(current), null);
  };
  el.snapshot.onclick = () => {
    if (!current || el.video.readyState < 2 || !el.video.videoWidth) { trayMsg("영상이 아직 준비되지 않았습니다."); return; }
    try {
      const c = document.createElement("canvas");
      c.width = el.video.videoWidth; c.height = el.video.videoHeight;
      c.getContext("2d").drawImage(el.video, 0, 0, c.width, c.height);
      c.toBlob((blob) => {
        if (!blob) return trayMsg("이미지를 만들지 못했습니다.");
        const safe = String(nameOf(current)).replace(/[\\/:*?"<>|]+/g, "_").replace(/\.[^.]+$/, "");
        download(`${safe}_${clock(el.video.currentTime * 1000).replace(/:/g, "-")}.png`, blob);
        trayMsg("현재 화면을 이미지로 저장했습니다.");
      }, "image/png");
    } catch { trayMsg("이 영상은 이미지로 저장할 수 없습니다."); }
  };
  if (el.exportClip) {
    el.exportClip.onclick = async () => {
      if (!current || !current.video_url || C.mock) {
        trayMsg("실제 등록된 영상에서만 구간 MP4를 저장할 수 있습니다.");
        return;
      }
      const clipBase = url(current.video_url).replace(/\/video(\?.*)?$/, "/clip");
      const centerMs = el.video.readyState >= 1 ? Math.round(el.video.currentTime * 1000) : Math.round(playMs(current));
      const startMs = Math.max(0, centerMs - 10000);
      const endMs = centerMs + 10000;
      const clipUrl = `${clipBase}?start_ms=${startMs}&end_ms=${endMs}`;
      el.exportClip.disabled = true;
      trayMsg("증거용 구간 영상(앞뒤 10초 MP4)을 추출하는 중…");
      try {
        const res = await fetch(clipUrl);
        if (!res.ok) {
          let detail = "구간 영상 저장에 실패했습니다.";
          try { const body = await res.json(); if (body && body.detail) detail = body.detail; } catch {}
          trayMsg(detail);
          return;
        }
        const blob = await res.blob();
        const safe = String(nameOf(current)).replace(/[\\/:*?"<>|]+/g, "_").replace(/\.[^.]+$/, "");
        download(`${safe}_${clock(startMs).replace(/:/g, "-")}_clip.mp4`, blob);
        trayMsg("구간 영상(MP4)을 저장했습니다.");
      } catch {
        trayMsg("구간 영상 추출 중 서버와 연결이 끊어졌습니다.");
      } finally {
        el.exportClip.disabled = !current;
      }
    };
  }

  tray.load(); renderTray();
  drawBox();

  // 점검용 훅 (Playwright 등에서 사용)
  window.__ui = { boxTransform, get seekErrorMs() { return lastSeekErrorMs; }, get saved() { return tray.items; } };
})();
