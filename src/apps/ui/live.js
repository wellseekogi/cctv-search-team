// 서비스 상태 표시와 영상 등록. 실제 서버(team_search.live)에서만 동작하며 예시 화면(mock)에서는 아무것도 하지 않는다.
if (!window.UI_CONFIG.mock) {
  const C = window.UI_CONFIG;
  const byId = (id) => document.getElementById(id);
  const badge = byId("modeBadge"), dialog = byId("ingestDialog"), openBtn = byId("openIngest");
  const stages = { queued: "대기 중", processing: "분석 중 (장면 선별·벡터 저장)", ready: "검색 가능", failed: "처리 실패" };
  const GALLERY_ALL = "gallery_all";
  let hasLive = null;          // /api/status가 있는 통합 서버인가 (D 단독 API는 없음)
  let timer = null;

  function setBadge(text, kind) { badge.textContent = text; badge.className = "pill" + (kind ? " " + kind : ""); }

  if (C.default_gallery === GALLERY_ALL) {
    const gallery = byId("gallery");
    gallery.add(new Option("기본 제공 영상 전체", GALLERY_ALL), 0);
    gallery.value = GALLERY_ALL;
  }

  function renderJobs(jobs) {
    byId("jobs").replaceChildren(...jobs.map((job) => {
      const row = document.createElement("li");
      const name = document.createElement("strong");
      name.textContent = job.name;
      const state = document.createElement("span");
      state.className = "st " + job.state;
      const detail = job.state === "ready"
        ? ` · 장면 ${job.vectors}개 저장`
        : (job.state === "processing" && job.progress ? ` · ${job.progress}` : "");
      state.textContent = (stages[job.state] || job.state) + detail;
      row.append(name, state);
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

  async function sendClip(file) {
    if (!/\.mp4$/i.test(file.name) && file.type !== "video/mp4") throw new Error(`${file.name}: MP4 파일만 올릴 수 있습니다.`);
    if (file.size > C.clip_max_bytes) throw new Error(`${file.name}: 최대 크기(${formatMaxBytes(C.clip_max_bytes)})를 넘습니다.`);
    const d = await clipDuration(file);
    if (C.clip_max_seconds > 0 && d !== null && d > C.clip_max_seconds)
      throw new Error(`${file.name}: ${Math.round(d)}초입니다. 최대 ${formatMaxSeconds(C.clip_max_seconds)} 이하 영상만 올릴 수 있습니다.`);
    const response = await fetch("/api/events/clip?name=" + encodeURIComponent(file.name), { method: "POST", body: file });
    let result = {};
    try { result = await response.json(); } catch { /* 본문 없음 */ }
    if (!response.ok) {
      const msg = (result.error && result.error.message) || (typeof result.detail === "string" && result.detail) || "전송에 실패했습니다.";
      throw new Error(`${file.name}: ${msg}`);
    }
  }

  async function sendAll(files) {
    const list = [...files];
    if (!list.length) return;
    const errors = [];
    let ok = 0;
    for (const [i, file] of list.entries()) {
      message(`전송 중… (${i + 1}/${list.length}) ${file.name}`);
      try { await sendClip(file); ok++; } catch (err) { errors.push(err.message); }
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
