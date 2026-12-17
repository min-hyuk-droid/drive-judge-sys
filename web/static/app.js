// 두올낫(Do or Not) — 화면 동작 (서버 API: /api/analyze, /api/judge, /api/exclude)
const $ = (id) => document.getElementById(id);
const LV = { "운행 가능": "ok", "점검 권장": "check", "수리 필요": "repair", "판정 불가": "undecided" };
const RANK = { "수리 필요": 0, "점검 권장": 1, "운행 가능": 2 };
const NEXT = {
  "수리 필요": ["운행을 미루고 정비소에 수리를 맡기세요.",
                "차를 옮겨야 하면 가입한 보험사의 긴급출동(견인) 서비스를 이용할 수 있어요."],
  "점검 권장": ["당장 운행은 가능해 보이지만, 가까운 시일 안에 정비소에서 확인받으세요.",
                "손상 부위 사진을 남겨 두면 나중에 비교하기 좋아요."],
  "운행 가능": ["운행에 지장이 없어 보여요.",
                "손상이 커지거나 녹이 생기는지 가끔 확인하세요."],
  "판정 불가": ["손상 부위가 화면 가운데에 크게 보이도록 가까이서 다시 찍어 주세요.",
                "빛 반사가 심하면 각도를 조금 바꿔 찍어 주세요."],
};
const OPTS = {
  yesno: [["true", "예"], ["false", "아니오"], ["null", "모르겠음"]],
  // 11/27 v7: 6cm 기준을 빼고 '22cm 넘음' 여부만 물음 (찌그러짐 작고 큼은 접힘 · 패임 질문으로). 축구공 둘레 68~70cm → 지름 약 22cm
  size: [["medium", "22cm 이하"], ["large", "22cm 넘음<small>축구공 지름보다 큼</small>"], ["null", "모르겠음"]],
};
const ANS_KO = { loose: "덜렁거림", light: "라이트 이상", lamp_damage: "램프 손상", sharp: "날카로운 파손", hole: "구멍 · 찢어짐", plate: "번호판 손상",
                 tire: "타이어 옆면 손상", hood: "본넷 걸림 이상", door: "문 이상", fold: "접힘 · 깊은 패임", size: "크기", noise: "소리", paint: "도장 벗겨짐" };
const VAL_KO = { true: "예", false: "아니오", small: "22cm 이하", medium: "22cm 이하", large: "22cm 넘음" };
// 카카오맵 link/search 형식 — 2026-11-19 브라우저로 열어 '자동차 정비소' 검색 결과가 뜨는 것 확인
const MAP_URL = (q) => "https://map.kakao.com/link/search/" + encodeURIComponent(q);
// 페이지 안 지도: 구글지도 공유용 주소(output=embed, 키 불필요). 11/19 확인 — 카카오맵은 페이지 안에서 검색 결과가 안 나오고, 네이버지도는 X-Frame-Options: DENY
const EMBED_URL = (q) => "https://maps.google.com/maps?q=" + encodeURIComponent(q) + "&output=embed";
const SHOW_N = 5;

let state = blank();
let showParts = false;   // 부위 인식 영역 표시 (분석 자세히 안에서 켬)
function blank() { return { id: null, width: 0, height: 0, shapes: null, result: null, answers: {}, seconds: 0, samAdded: 0, pick: null, busy: false }; }

// ── 12/03 기능 A: 잘못 잡은 손상 빼기 ─────────────────────────────
// 서버는 뺀 손상을 dp 에서 지우지 않고 번호(idx)만 기억함 → 판정 항목 it.idx 로 사진의 다각형(data-i)과 짝을 맞춤.
// 화면 번호는 남은 손상만 1, 2, 3… 으로 다시 매기고, 뺀 손상은 번호 없이 회색 점선으로 보여 줌.
function exSet() { return new Set(state.result?.excluded || []); }
function itemOf() { const m = {}; (state.result?.items || []).forEach((it, k) => { m[it.idx ?? k] = it; }); return m; }
function dispNo() {
  const ex = exSet(), no = {}; let n = 0;
  (state.shapes?.damages || []).forEach((_, i) => { if (!ex.has(i)) no[i] = ++n; });
  return no;
}
function pick(i) {
  if (!state.id || state.busy || i === null || Number.isNaN(i)) return;
  state.pick = state.pick === i ? null : i;
  drawOverlay(); renderPick();
}
function renderPick(msg) {
  const bar = $("pick-bar"), onAskOrResult = !$("view-ask").hidden || !$("view-result").hidden;
  bar.hidden = !state.id || !onAskOrResult || !state.shapes?.damages.length;
  if (bar.hidden) return;
  const i = state.pick, ex = exSet(), it = itemOf()[i], no = dispNo();
  bar.classList.toggle("hint", i === null && !msg);
  if (msg) { bar.innerHTML = `<span class="pick-t err">${esc(msg)}</span><button class="link" id="pick-close">닫기</button>`; }
  else if (i === null) { bar.innerHTML = `<span class="pick-t">사진의 손상 표시나 번호를 누르면, AI가 잘못 잡은 손상을 빼고 다시 판정할 수 있어요.</span>`; }
  else if (ex.has(i)) {
    bar.innerHTML = `<span class="pick-t"><b class="num off">–</b> ${esc(state.shapes.types_ko?.[i] || "손상")} · 손상 아님으로 뺀 곳</span>
      <button class="btn btn-line" id="pick-in">다시 넣기</button><button class="link" id="pick-close">닫기</button>`;
  } else if (it) {
    const k = LV[it.level] || "check";
    bar.innerHTML = `<span class="pick-t"><b class="num ${k}">${no[i]}</b> ${it.part_ko ? esc(it.part_ko) + " " : ""}${esc(it.type_ko)} · <span class="val ${k}">${esc(it.level)}</span></span>
      <button class="btn btn-line" id="pick-out">손상 아님으로 빼기</button><button class="link" id="pick-close">닫기</button>`;
  }
  $("pick-out")?.addEventListener("click", () => excludeDamage(i, true));
  $("pick-in")?.addEventListener("click", () => excludeDamage(i, false));
  $("pick-close")?.addEventListener("click", () => { state.pick = null; drawOverlay(); renderPick(); });
}
async function excludeDamage(i, out, reset = false) {
  if (state.busy) return;
  const it = itemOf()[i];
  // 권장안 1: 확실한 수리 필요 손상은 한 번 더 확인
  if (out && it && it.level === "수리 필요" && it.certain &&
      !confirm("이 손상은 '수리 필요'로 판정된 확실한 손상이에요.\n정말 손상이 아닌가요? 빼면 판정이 낮아질 수 있어요.")) return;
  const onAsk = !$("view-ask").hidden;
  if (onAsk) state.answers = collect();   // 질문 화면에서 고른 답을 잃지 않게
  state.busy = true;
  try {
    const body = reset ? { id: state.id, reset: true, answers: state.answers } : { id: state.id, idx: i, excluded: out, answers: state.answers };
    const j = await post("/api/exclude", body);
    state.result = j.result; state.shapes = j.shapes; state.pick = null;
    drawOverlay();
    if (onAsk && j.result.asks.length && j.result.level !== "판정 불가") renderAsk(); else renderResult();
  } catch (e) { renderPick(e.message); }
  finally { state.busy = false; }
}

function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function show(view) {
  for (const v of ["idle", "loading", "ask", "result", "sam", "error"]) $("view-" + v).hidden = v !== view;
  const step = { idle: 1, loading: state.id ? 2 : 1, ask: 2, sam: 2, result: 3, error: 1 }[view];
  document.querySelectorAll("#steps span").forEach((s) => s.classList.toggle("on", +s.dataset.step === step));
  $("left-result").hidden = view !== "result";
  renderPick();   // 기능 A: 질문 · 결과 화면에서만 선택 막대를 보여 줌 (SAM 편집 중에는 숨김)
}
function setHead(title, lead) {
  document.querySelector(".head").hidden = !title;   // 11/19: 질문 · 분석 단계에서는 왼쪽 큰 제목을 숨김 (오른쪽 카드와 겹침)
  $("page-lead").hidden = typeof lead !== "string";   // 11/23: 첫 화면에만 한계 문구 (외관만 봄)
  if (typeof lead === "string") $("page-lead").textContent = lead;
  // 제목 아래 메타 줄(사진 1장 · 손상 n곳 · 분석 n초)은 11/19 에 뺌. 분석 시간도 11/20 '분석 자세히' 에서 뺌
  $("page-title").textContent = title;
}
function fail(msg) { $("error-msg").textContent = msg; show("error"); }

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({ error: "서버 응답을 읽지 못했어요." }));
  if (!r.ok || j.error) throw new Error(j.error || "서버 오류 (" + r.status + ")");
  return j;
}

// ── 1. 사진 올리기 ───────────────────────────────────────────────
function readFile(file) {
  return new Promise((ok, no) => { const fr = new FileReader(); fr.onload = () => ok(fr.result); fr.onerror = no; fr.readAsDataURL(file); });
}
async function startWith(dataUrl) {
  if (typeof samManual !== "undefined") samManual.exit();
  $("sam-open").hidden = true; $("sam-notice").hidden = true; $("sam-intro").hidden = true;
  $("img").src = dataUrl;
  $("drop-wrap").hidden = true; $("photo").hidden = false; $("overlay").innerHTML = "";
  setHead(null);
  show("loading");
  try {
    const j = await post("/api/analyze", { image: dataUrl });
    state = { id: j.id, width: j.width, height: j.height, shapes: j.shapes, result: j.result, answers: {}, seconds: j.seconds, samAdded: 0, pick: null, busy: false };
    $("sam-open").hidden = false;
    $("sam-intro").hidden = false;
    drawOverlay();
    if (j.result.level === "판정 불가" || !j.result.asks.length) renderResult(); else renderAsk();
  } catch (e) { fail(e.message); }
}
$("file").addEventListener("change", async (e) => { const f = e.target.files[0]; if (f) startWith(await readFile(f)); e.target.value = ""; });
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => {
  e.preventDefault(); drop.classList.remove("over");
  const f = [...e.dataTransfer.files].find((x) => x.type.startsWith("image/"));
  if (f) startWith(await readFile(f));
});
// 12/03: 시작 화면의 '예시 사진으로 해 보기'는 뺌 (서버 /api/samples 는 그대로 둠)

// ── 사진 위 표시 ─────────────────────────────────────────────────
function drawOverlay() {
  const svg = $("overlay"), { width: W, height: H, shapes, result } = state;
  if (!shapes) return;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const items = itemOf(), ex = exSet(), no = dispNo(), r = Math.max(W, H) / 48;   // 기능 A: 판정은 idx 로 찾음 (뺀 손상은 판정 항목에 없음)
  let html = "";
  if (showParts) {
    for (const p of shapes.parts) for (const poly of p.polys) html += `<polygon class="part" points="${poly.join(" ")}"><title>${esc(p.name_ko)}</title></polygon>`;
  }
  if ($("show-dmg").checked) {
    shapes.damages.forEach((polys, i) => {
      const c = ex.has(i) ? "off" : (LV[items[i]?.level] || "check");
      const extra = (shapes.sources?.[i] === "sam" ? " manual" : "") + (state.pick === i ? " sel" : "");
      for (const poly of polys) html += `<polygon class="dmg ${c}${extra}" data-i="${i}" points="${poly.join(" ")}"></polygon>`;
    });
    // 11/20: 번호는 손상 영역 바로 위에 (가운데에 두면 작은 손상을 가림). 위가 사진 밖이면 아래에, 다른 번호와 겹치면 옆으로 비킴
    const placed = [], gap = r * 0.5;
    shapes.damages.forEach((polys, i) => {
      if (ex.has(i)) return;   // 기능 A: 뺀 손상은 번호 없음
      const pts = polys.flat(); if (!pts.length) return;
      const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
      const top = Math.min(...ys), bottom = Math.max(...ys);
      let x = (Math.min(...xs) + Math.max(...xs)) / 2;
      let y = top - gap - r >= r ? top - gap - r : Math.min(bottom + gap + r, H - r);
      for (let k = 0; k < 8 && placed.some((p) => Math.hypot(p[0] - x, p[1] - y) < r * 2.2); k++) x += r * 2.3;
      x = Math.min(Math.max(x, r), W - r);
      placed.push([x, y]);
      const c = LV[items[i]?.level] || "check";
      html += `<g class="tag" data-i="${i}"><circle cx="${x}" cy="${y}" r="${r}" style="fill:var(--${c})"></circle><text x="${x}" y="${y}" font-size="${r * 1.05}">${no[i]}</text></g>`;
    });
  }
  svg.innerHTML = html;
}
function highlight(i, on) { document.querySelectorAll(`#overlay .dmg[data-i="${i}"]`).forEach((p) => p.classList.toggle("hl", on)); }
$("show-dmg").addEventListener("change", drawOverlay);
// 기능 A: 사진 위 손상 테두리나 번호를 누르면 선택 (같은 걸 다시 누르면 선택 해제)
$("overlay").addEventListener("click", (e) => { const el = e.target.closest("[data-i]"); if (el) pick(+el.dataset.i); });

// ── 2. 확인 질문 ─────────────────────────────────────────────────
function renderAsk() {
  const n = (state.result.items || []).length;
  setHead(null);
  $("ask-form").innerHTML = state.result.asks.map((a) => {
    const opts = a.id === "size" ? OPTS.size : OPTS.yesno;
    const cur = state.answers[a.id] === undefined || state.answers[a.id] === null ? "null" : String(state.answers[a.id]);
    return `<div class="q"><p class="q-t">${esc(a.q)}</p><div class="opts ${opts.length === 4 ? "four" : ""}">${opts.map(([v, t]) =>
      `<label><input type="radio" name="${a.id}" value="${v}" ${v === cur ? "checked" : ""}>${t}</label>`).join("")}</div></div>`;
  }).join("");
  show("ask");
}
function collect() {
  const ans = { ...state.answers };
  for (const a of state.result.asks) {
    const v = document.querySelector(`#ask-form input[name="${a.id}"]:checked`)?.value ?? "null";
    ans[a.id] = v === "true" ? true : v === "false" ? false : v === "null" ? null : v;
  }
  return ans;
}
async function judgeWith(ans) {
  show("loading");
  try {
    const j = await post("/api/judge", { id: state.id, answers: ans });
    state.answers = ans; state.result = j.result;
    drawOverlay(); renderResult();
  } catch (e) { fail(e.message); }
}
$("ask-go").addEventListener("click", (e) => { e.preventDefault(); judgeWith(collect()); });
$("ask-skip").addEventListener("click", (e) => { e.preventDefault(); renderResult(); });

// ── 3. 결과 ──────────────────────────────────────────────────────
function renderResult() {
  const r = state.result, cls = LV[r.level] || "undecided", items = r.items || [];
  const ex = [...exSet()], no = dispNo();   // 기능 A
  const answered = Object.entries(state.answers).filter(([, v]) => v !== null && v !== undefined);
  setHead(r.all_excluded ? "판정할 손상이 없어요" : r.level === "판정 불가" ? "손상을 찾지 못했어요" : "판정 결과",
          ["사진 1장", `손상 ${items.length}곳 찾음`, answered.length ? `질문 ${answered.length}개 답함` : "사진만으로 판정", `분석 ${state.seconds}초`]);

  // 오른쪽 카드
  const cnt = { "수리 필요": 0, "점검 권장": 0, "운행 가능": 0 };
  items.forEach((it) => { cnt[it.level] = (cnt[it.level] || 0) + 1; });
  let c = `<p class="card-label">운행 판정</p><p class="verdict ${cls}">${esc(r.level)}</p><p class="sub">${esc(r.summary)}</p>`;
  // 11/20: 운전자 답 때문에 판정이 올라간 경우 — 그 답을 판정 바로 아래에 보여 줌 (아래 개수 상자는 사진 결과만 셈)
  if ((r.by_answer || []).length) {
    c += `<div class="by-ans"><p>이렇게 답하셨어요</p><ul>` +
      r.by_answer.map((t) => `<li>${esc(t)} <b class="${cls}">→ ${esc(r.level)}</b></li>`).join("") + `</ul></div>`;
  }
  if (r.warning) c += `<div class="warn">${esc(r.warning)}</div>`;   // 확실한 손상이 없을 때 (11/19)
  if (items.length) {
    c += `<div class="box" style="margin-top:18px">` + ["수리 필요", "점검 권장", "운행 가능"].map((lv) =>
      `<div class="count-row"><span>${lv}</span><b class="${cnt[lv] ? LV[lv] : "zero"}">${cnt[lv]}곳</b></div>`).join("") + `</div>`;
  }
  // 기능 A: 사용자가 뺀 손상이 있으면 항상 표시 (결과 저장 · 인쇄에도 남음)
  if (ex.length) c += `<div class="note ex-note">사용자가 손상 아님으로 뺀 곳 ${ex.length}곳 (판정에서 제외)</div>`;
  for (const n of r.notes || []) c += `<div class="note">${esc(n)}</div>`;
  if (r.level === "수리 필요" || r.level === "점검 권장") {
    c += `<button class="btn btn-primary btn-block" id="shop-btn">근처 정비소 찾기</button>`;
  } else if (r.level === "판정 불가") {
    c += `<button class="btn btn-primary btn-block" id="retake">다른 사진 올리기</button>`;
  } else {
    c += `<button class="btn btn-line btn-block" id="save-main">결과 저장</button>`;
  }
  const subs = [];
  if (r.level !== "운행 가능") subs.push(`<button id="save">결과 저장</button>`);
  if (r.asks?.length) subs.push(`<button id="re-ask">${answered.length ? "답 바꾸기" : "질문에 답하기"}</button>`);
  if (r.level !== "판정 불가") subs.push(`<button id="again">다른 사진</button>`);
  if (subs.length) c += `<div class="sub-links">${subs.join("")}</div>`;
  // 11/20: 판정 불가여도 덜렁거림 · 틈 질문에 답할 수 있게 함 (답이 '예'면 수리 필요)
  if (r.asks?.length && !answered.length) c += `<p class="fine">${r.level === "판정 불가"
    ? "사진에 안 보여도 부품이 덜렁거리거나 차체와 틈이 벌어졌다면 '질문에 답하기'를 눌러 주세요."
    : "확인 질문에 답하면 판정이 더 정확해져요."}</p>`;
  c += `<p class="fine">${esc(r.limit || "")}</p>`;
  $("view-result").innerHTML = c;

  // 왼쪽 구역
  let L = "";
  if (items.length) {
    const order = items.map((_, i) => i).sort((a, b) => (RANK[items[a].level] - RANK[items[b].level]) || (items[b].conf - items[a].conf));
    const row = (i) => {
      const it = items[i], k = LV[it.level];
      return `<li class="row" data-i="${it.idx ?? i}"><span class="num ${k}">${no[it.idx ?? i] ?? i + 1}</span>
        <div><p class="name">${it.part_ko ? esc(it.part_ko) + " " : ""}${esc(it.type_ko)}${it.source === "sam" ? '<span class="sam-source">사용자 추가</span>' : ""}</p><p class="why">${esc(it.why)}</p>${it.law ? `<p class="law">${esc(it.law)}</p>` : ""}</div>
        <span class="val ${k}">${esc(it.level)}</span></li>`;
    };
    L += `<section class="block"><h2>손상 상태<small>심한 순 · 번호는 사진 표시와 같아요</small></h2><ul class="rows">${order.slice(0, SHOW_N).map(row).join("")}</ul>`;
    if (order.length > SHOW_N) L += `<ul class="rows" id="more-rows" hidden>${order.slice(SHOW_N).map(row).join("")}</ul>
      <button class="btn btn-line more-btn" id="more-btn">나머지 ${order.length - SHOW_N}곳 더 보기</button>`;
    L += `</section>`;
  }
  // 기능 A: 뺀 손상 목록 — 하나씩 다시 넣기, 또는 처음 결과로
  if (ex.length) {
    L += `<section class="block"><h2>손상 아님으로 뺀 곳<small>판정에서 제외했어요 · 잘못 뺐다면 다시 넣을 수 있어요</small></h2><ul class="rows">`
      + ex.map((i) => `<li class="row off" data-i="${i}"><span class="num off">–</span>
          <div><p class="name">${esc(state.shapes.types_ko?.[i] || "손상")}${state.shapes.sources?.[i] === "sam" ? '<span class="sam-source">사용자 추가</span>' : ""}</p><p class="why">손상 아님으로 뺌</p></div>
          <button class="btn btn-line ex-in" data-in="${i}">다시 넣기</button></li>`).join("")
      + `</ul><button class="btn btn-line" id="ex-reset" style="margin-top:12px">처음 결과로</button></section>`;
  }
  if (r.level === "수리 필요" || r.level === "점검 권장") {
    L += `<section class="block" id="shop-sec" hidden><h2>근처 정비소<small><a class="map-out" href="${MAP_URL("자동차 정비소")}" target="_blank" rel="noopener">카카오맵에서 크게 보기 ↗</a></small></h2>
      <div class="map-box" id="map-box"></div></section>`;
  }
  // 11/20: 램프 문구는 램프 손상으로 수리 필요가 나온 경우만 (예전엔 수리 필요면 항상 붙었음)
  const lampHit = r.level === "수리 필요" && (items.some((it) => it.level === "수리 필요" && it.why.startsWith("램프 손상"))
                  || state.answers.light === true || state.answers.lamp_damage === true);
  const next = (NEXT[r.level] || []).concat(lampHit ? ["램프가 손상됐으니 특히 야간 · 우천 운행을 피하세요."] : []);
  L += `<section class="block"><h2>다음에 할 일</h2><div class="graybox"><ul>${next.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></div></section>`;
  // 법적 근거 — 판정을 정한 손상의 조문 + 수리 필요일 때 운행 금지 조문 (docs/analysis/법령근거_정리.txt)
  if ((r.laws || []).length || (r.basis || []).length) {
    // 11/27 v7: 금감원 기준(구멍 · 찢어짐)만 있을 때는 '법적 근거' 대신 '판정 근거' (법령 조문이 아니므로)
    const lawOnly = !(r.laws || []).some((t) => t.startsWith("금융감독원")) || (r.basis || []).length;
    L += `<section class="block"><h2>${lawOnly ? "법적 근거" : "판정 근거"}<small>${lawOnly ? "국가법령정보센터 원문 기준 · 참고용" : "공식 기준 원문 · 참고용"}</small></h2><ul class="rows">`
      + (r.laws || []).map((t) => `<li class="law-row"><span class="law-tag">기준</span><p>${esc(t)}</p></li>`).join("")
      + (r.basis || []).map((t) => `<li class="law-row"><span class="law-tag strong">운행</span><p>${esc(t)}</p></li>`).join("")
      + `</ul></section>`;
  }
  if (items.length) {
    L += `<section class="block"><h2>분석 자세히</h2>
      <button class="btn btn-line" id="detail-btn">분석 내용 펼치기</button>
      <div id="detail-box" hidden>
        <h3 class="detail-h">판정 과정</h3>
        <ol class="steps">${(r.steps || []).map((s) => `<li><span>${esc(s.t)}</span><b class="${LV[s.lv] || "undecided"}">${esc(s.lv)}</b></li>`).join("")}
          <li class="final"><span>최종 판정</span><b class="${cls}">${esc(r.level)}</b></li></ol>
        <h3 class="detail-h">손상별 판정</h3>
        <!-- 확신도 · 적용 기준 열은 11/23 에 화면에서 뺌 (값은 /api 결과 it.conf · it.rule 에 그대로 있음) -->
        <table class="detail"><tr><th>번호</th><th>손상</th><th>부위</th><th>판정</th></tr>
        ${items.map((it, i) => `<tr><td>${no[it.idx ?? i] ?? i + 1}</td><td>${esc(it.type_ko)}</td><td>${esc(it.part_ko || "-")}</td>
          <td class="${LV[it.level]}">${esc(it.level)}</td></tr>`).join("")}</table>
        <button class="btn btn-line" id="part-btn" style="margin-top:14px">${showParts ? "부위 인식 영역 사진에서 숨기기" : "부위 인식 영역 사진에 표시"}</button>
        <p class="detail-note">부위 인식: ${[...new Set(state.shapes.parts.map((p) => p.name_ko))].map(esc).join(", ") || "없음"}</p>
        <p class="detail-note">운전자 답: ${answered.map(([k, v]) => esc(ANS_KO[k] || k) + " " + esc(VAL_KO[v] || v)).join(", ") || "없음"}</p>
        ${(r.note_refs || []).map((t) => `<p class="detail-note">${esc(t)}</p>`).join("")}
      </div></section>`;
  }
  $("left-result").innerHTML = L;
  show("result");

  // 동작 연결
  for (const id of ["save", "save-main"]) $(id)?.addEventListener("click", () => {
    const t = document.title; document.title = "두올낫_판정결과";   // PDF 저장 시 기본 파일 이름
    window.addEventListener("afterprint", () => { document.title = t; }, { once: true });
    window.print();
  });
  $("re-ask")?.addEventListener("click", renderAsk);
  $("again")?.addEventListener("click", reset);
  $("retake")?.addEventListener("click", reset);
  $("more-btn")?.addEventListener("click", (e) => { $("more-rows").hidden = false; e.target.remove(); });
  $("shop-btn")?.addEventListener("click", () => {
    const sec = $("shop-sec"); sec.hidden = false;
    if (!$("map-box").firstChild) $("map-box").innerHTML = `<iframe title="근처 자동차 정비소 지도" src="${EMBED_URL("자동차 정비소")}" loading="lazy" referrerpolicy="no-referrer-when-downgrade"></iframe>`;
    sec.scrollIntoView({ behavior: "smooth", block: "start" });
  });
  $("part-btn")?.addEventListener("click", (e) => { showParts = !showParts; drawOverlay(); e.target.textContent = showParts ? "부위 인식 영역 사진에서 숨기기" : "부위 인식 영역 사진에 표시"; });
  $("detail-btn")?.addEventListener("click", (e) => { const b = $("detail-box"); b.hidden = !b.hidden; e.target.textContent = b.hidden ? "분석 내용 펼치기" : "분석 내용 접기"; });
  document.querySelectorAll("#left-result .row").forEach((el) => {
    el.addEventListener("mouseenter", () => highlight(el.dataset.i, true));
    el.addEventListener("mouseleave", () => highlight(el.dataset.i, false));
    // 기능 A: 목록 줄을 눌러도 사진에서 선택한 것과 같게 (다시 넣기 버튼은 제외)
    el.addEventListener("click", (e) => { if (!e.target.closest(".ex-in")) { pick(+el.dataset.i); $("photo").scrollIntoView({ behavior: "smooth", block: "start" }); } });
  });
  document.querySelectorAll("#left-result .ex-in").forEach((b) => b.addEventListener("click", () => excludeDamage(+b.dataset.in, false)));
  $("ex-reset")?.addEventListener("click", () => excludeDamage(null, false, true));
}

// ── 처음으로 ─────────────────────────────────────────────────────
function reset() {
  if (typeof samManual !== "undefined") samManual.exit();
  $("sam-open").hidden = true; $("sam-notice").hidden = true; $("sam-intro").hidden = true;
  state = blank(); showParts = false;
  $("photo").hidden = true; $("drop-wrap").hidden = false; $("img").removeAttribute("src"); $("overlay").innerHTML = "";
  $("left-result").innerHTML = "";
  setHead("사진 한 장으로 계속 타도 되는지 알려 드려요", "외관 사진만 봐요. 차 안쪽 상태나 실제 주행 안전은 판단할 수 없어요.");
  show("idle");
  window.scrollTo({ top: 0 });
}
$("reset").addEventListener("click", reset);
$("error-reset").addEventListener("click", reset);
$("sam-open").addEventListener("click", () => samManual.enter());
