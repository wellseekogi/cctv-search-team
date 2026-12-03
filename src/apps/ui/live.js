// 서비스 상태 표시와 영상 등록. 실제 서버(team_search.live)에서만 동작하며 예시 화면(mock)에서는 아무것도 하지 않는다.
if (!window.UI_CONFIG.mock) {
  const C = window.UI_CONFIG;
  const byId = (id) => document.getElementById(id);
  const badge = byId("modeBadge"), dialog = byId("ingestDialog"), openBtn = byId("openIngest");
  const stages = { queued: "대기 중", processing: "분석 중 (장면 선별·벡터 저장)", ready: "검색 가능", failed: "처리 실패" };
  const GALLERY_ALL = "gallery_all";
  let hasLive = null;          // /api/status가 있는 통합 서버인가 (D 단독 API는 없음)
  let timer = null;
  let uploading = false;

  const formatBytes = (b) => {
    if (b == null || !Number.isFinite(b)) return "";
    if (b >= 1024 ** 3) return `${(b / (1024 ** 3)).toFixed(1)} GB`;
    if (b >= 1024 ** 2) return `${(b / (1024 ** 2)).toFixed(1)} MB`;
    if (b >= 1024) return `${Math.round(b / 1024)} KB`;
    return `${b} B`;
  };

  function syncVideoSelect(jobs) {
    const sel = byId("videoSelect");
    if (!sel) return;
    const prev = sel.value;
    const readyClips = jobs.filter((j) => j.state === "ready" && j.kind === "clip");
    sel.replaceChildren(new Option("전체 영상", ""));
    for (const job of readyClips) {
      sel.add(new Option(job.name, job.id));
    }
    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  }

  async function deleteJob(job) {
    if (!confirm(`"${job.name}" 영상을 삭제할까요?\n(원본 파일과 검색 인덱스가 함께 삭제됩니다)`)) return;
    try {
      const r = await fetch("/api/events/" + encodeURIComponent(job.id), { method: "DELETE" });
      let body = {};
      try { body = await r.json(); } catch {}
      if (!r.ok) {
        const msg = (typeof body.detail === "string" && body.detail) || "삭제에 실패했습니다.";
        message(`${job.name}: ${msg}`, true);
        return;
      }
      message(`"${job.name}" 영상을 삭제했습니다.`, false);
      clearTimeout(timer); poll();
    } catch {
      message(`${job.name}: 삭제 요청 중 서버와 연결이 끊어졌습니다.`, true);
    }
  }

  function setBadge(text, kind) { badge.textContent = text; badge.className = "pill" + (kind ? " " + kind : ""); }

  if (C.default_gallery === GALLERY_ALL) {
    const gallery = byId("gallery");
    gallery.add(new Option("기본 제공 영상 전체", GALLERY_ALL), 0);
    gallery.value = GALLERY_ALL;
  }

  function renderJobs(jobs) {
    syncVideoSelect(jobs);
    byId("jobs").replaceChildren(...jobs.map((job) => {
      const row = document.createElement("li");
      const name = document.createElement("strong");
      const sizeText = formatBytes(job.size_bytes);
      name.textContent = sizeText ? `${job.name} (${sizeText})` : job.name;
      const state = document.createElement("span");
      state.className = "st " + job.state;
      const detail = job.state === "ready"
        ? ` · 장면 ${job.vectors}개 저장`
        : (job.state === "processing" && job.progress ? ` · ${job.progress}` : "");
      state.textContent = (stages[job.state] || job.state) + detail;
      row.append(name, state);
      if (job.state === "ready" || job.state === "failed") {
        const del = document.createElement("button");
        del.type = "button";
        del.className = "btn sm";
        del.textContent = "삭제";
        del.style.marginLeft = "auto";
        del.onclick = () => deleteJob(job);
        row.append(del);
      }
      if (job.error) { const e = document.createElement("span"); e.className = "err"; e.textContent = job.error; row.append(e); }
      return row;
    }));
  }

  async function refreshLive() {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (response.status === 404) return null;            // D 단독 API
    if (!response.ok) throw new Error("status " + response.status);
    const s = await response.json();
    openBtn.hidden = false;
    setBadge(s.llm_ready ? `검색 준비됨 · 장면 ${s.vectors}개` : "안내 모델 연결 끊김 — 검색이 실패할 수 있습니다", s.llm_ready ? "ok" : "warn");
    const jobs = [...s.jobs, ...(s.b_t8_jobs || []).map((j) => ({ ...j, name: "B 객체 개선 · " + j.name }))];
    renderJobs(jobs);
    return jobs.some((j) => j.state === "queued" || j.state === "processing");
  }

  async function refreshHealth() {
    const r = await fetch(C.apiBase + "/health", { cache: "no-store" });
    if (!r.ok) throw new Error("health " + r.status);
    const h = await r.json();
    const g = (h.galleries || []).reduce((n, x) => n + (x.items || 0), 0);
    const ready = h.status === "ok" && h.index_ready && h.model_ready;
    setBadge(ready ? `검색 준비됨 · 장면 ${g}개` : "검색 서버 준비 중", ready ? "ok" : "warn");
    return false;
  }

  async function poll() {
    let active = false;
    try {
      if (hasLive !== false) {
        const live = await refreshLive();
        hasLive = live !== null;
        active = !!live;
      }
      if (hasLive === false) active = await refreshHealth();
    } catch {
      setBadge("서비스 연결 대기 중", "warn");
    }
    // 처리 중이거나 등록 창이 열려 있으면 자주, 아니면 드물게 확인한다. 숨겨진 탭에서는 쉰다.
    const wait = document.hidden ? 15000 : active || dialog.open ? 2000 : 10000;
    timer = setTimeout(poll, wait);
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { clearTimeout(timer); poll(); } });

  // ---------- 영상 등록 ----------
  const message = (text, error) => { const m = byId("uploadStatus"); m.textContent = text; m.className = error ? "error" : ""; };
  openBtn.onclick = () => { if (typeof dialog.showModal === "function") dialog.showModal(); else dialog.setAttribute("open", ""); clearTimeout(timer); poll(); };

  function clipDuration(file) {
    return new Promise((resolve) => {
      const v = document.createElement("video"), u = URL.createObjectURL(file);
      const done = (d) => { URL.revokeObjectURL(u); resolve(d); };
      const t = setTimeout(() => done(null), 5000);
      v.preload = "metadata";
      v.onloadedmetadata = () => { clearTimeout(t); done(Number.isFinite(v.duration) ? v.duration : null); };
      v.onerror = () => { clearTimeout(t); done(null); };      // 브라우저가 못 읽는 코덱이면 서버가 판단한다
      v.src = u;
    });
  }

  const formatMaxBytes = (b) => (b >= 1024 ** 3 && b % (1024 ** 3) === 0 ? `${b / (1024 ** 3)} GiB` : `${Math.round(b / (1024 ** 2))} MiB`);
  const formatMaxSeconds = (s) => (s >= 3600 && s % 3600 === 0 ? `${s / 3600}시간` : `${s}초`);

  const ALLOWED_VIDEO_RE = /\.(mp4|mov|mkv|avi|webm)$/i;

  function uploadWithProgress(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/events/clip?name=" + encodeURIComponent(file.name));
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && ev.total > 0 && onProgress) {
          onProgress(Math.min(100, Math.round((ev.loaded / ev.total) * 100)));
        }
      };
      xhr.onload = () => {
        let result = {};
        try { result = JSON.parse(xhr.responseText || "{}"); } catch { /* 본문 없음 */ }
        if (xhr.status >= 200 && xhr.status < 300) return resolve(result);
        const msg = (result.error && result.error.message) || (typeof result.detail === "string" && result.detail) || "전송에 실패했습니다.";
        reject(new Error(`${file.name}: ${msg}`));
      };
      xhr.onerror = () => reject(new Error(`${file.name}: 네트워크 오류로 전송이 중단되었습니다.`));
      xhr.send(file);
    });
  }

  async function sendClip(file, onProgress) {
    if (!ALLOWED_VIDEO_RE.test(file.name) && !(file.type && file.type.startsWith("video/")))
      throw new Error(`${file.name}: MP4·MOV·MKV·AVI·WebM 영상 파일만 올릴 수 있습니다.`);
    if (file.size > C.clip_max_bytes) throw new Error(`${file.name}: 최대 크기(${formatMaxBytes(C.clip_max_bytes)})를 넘습니다.`);
    const d = await clipDuration(file);
    if (C.clip_max_seconds > 0 && d !== null && d > C.clip_max_seconds)
      throw new Error(`${file.name}: ${Math.round(d)}초입니다. 최대 ${formatMaxSeconds(C.clip_max_seconds)} 이하 영상만 올릴 수 있습니다.`);
    await uploadWithProgress(file, onProgress);
  }

  window.addEventListener("beforeunload", (e) => {
    if (!uploading) return;
    e.preventDefault();
    e.returnValue = "영상 업로드가 진행 중입니다. 페이지를 벗어나면 전송이 취소됩니다.";
  });

  async function sendAll(files) {
    const list = [...files];
    if (!list.length) return;
    if (uploading) { message("현재 다른 영상을 전송 중입니다. 완료 후 다시 시도하세요.", true); return; }
    uploading = true;
    const errors = [];
    let ok = 0;
    try {
      for (const [i, file] of list.entries()) {
        message(`전송 중… (${i + 1}/${list.length}) ${file.name}`);
        try {
          await sendClip(file, (pct) => message(`전송 중… (${i + 1}/${list.length}) ${file.name} · ${pct}%`));
          ok++;
        } catch (err) {
          errors.push(err.message);
        }
      }
    } finally {
      uploading = false;
    }
    message((ok ? `${ok}개를 접수했습니다. 아래에서 처리 상태를 확인하세요.` : "") + (errors.length ? (ok ? " " : "") + errors.join(" ") : ""), errors.length > 0);
    clearTimeout(timer); poll();
  }

  byId("clip").onchange = async (event) => { await sendAll(event.target.files); event.target.value = ""; };
  const drop = byId("dropClip");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); sendAll(e.dataTransfer.files); });

  poll();
}
