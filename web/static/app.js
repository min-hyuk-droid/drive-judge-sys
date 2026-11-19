// 운행 판정 웹 — 화면 동작 (서버 API: /api/analyze, /api/judge, /api/samples)
const $ = (id) => document.getElementById(id);
const LV_CLASS = { "운행 가능": "ok", "점검 권장": "check", "수리 필요": "repair", "판정 불가": "undecided" };
const NEXT = {
  "수리 필요": ["운행을 미루고 정비소에 수리를 맡기세요.",
                "차를 옮겨야 하면 가입한 보험사의 긴급출동(견인) 서비스를 이용할 수 있어요.",
                "램프 손상이면 특히 야간 · 우천 운행을 피하세요."],
  "점검 권장": ["당장 운행은 가능해 보이지만, 가까운 시일 안에 정비소에서 확인받으세요.",
                "손상 부위 사진을 남겨 두면 나중에 비교하기 좋아요."],
  "운행 가능": ["운행에 지장이 없어 보여요.",
                "손상이 커지거나 녹이 생기는지 가끔 확인하세요."],
  "판정 불가": ["손상 부위가 화면 가운데에 크게 보이도록 가까이서 다시 찍어 주세요.",
                "빛 반사가 심하면 각도를 조금 바꿔 찍어 주세요."],
};
const OPTS = {
  yesno: [["true", "예"], ["false", "아니오"], ["null", "모르겠음"]],
  size: [["small", "신용카드보다 작음"], ["medium", "신용카드 ~ 축구공"], ["large", "축구공보다 큼"], ["null", "모르겠음"]],
};
// 지도 검색 링크 — 카카오맵 link/search 형식, 2026-11-19 브라우저로 열어 '자동차 정비소' 검색 결과가 뜨는 것 확인
const MAP_URL = (q) => "https://map.kakao.com/link/search/" + encodeURIComponent(q);

let state = { id: null, width: 0, height: 0, shapes: null, result: null, answers: {}, seconds: 0 };

function show(view) {
  for (const v of ["idle", "loading", "ask", "result", "error"]) $("view-" + v).hidden = v !== view;
  const step = { idle: 1, loading: 1, ask: 2, result: 3, error: 1 }[view];
  document.querySelectorAll("#steps span").forEach((s) => s.classList.toggle("on", +s.dataset.step === step));
}
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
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
  $("img").src = dataUrl;
  $("drop").hidden = true; $("photo").hidden = false;
  $("overlay").innerHTML = "";
  show("loading");
  try {
    const j = await post("/api/analyze", { image: dataUrl });
    state = { id: j.id, width: j.width, height: j.height, shapes: j.shapes, result: j.result, answers: {}, seconds: j.seconds };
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
async function loadSamples() {
  try {
    const list = await (await fetch("/api/samples")).json();
    if (!list.length) return;
    $("samples").innerHTML = list.map((s) => `<button class="sample" data-id="${esc(s.id)}"><img src="/samples/${esc(s.id)}" alt=""><span>${esc(s.label)}</span></button>`).join("");
    $("samples-wrap").hidden = false;
    $("samples").addEventListener("click", async (e) => {
      const b = e.target.closest(".sample"); if (!b) return;
      const blob = await (await fetch("/samples/" + b.dataset.id)).blob();
      startWith(await readFile(blob));
    });
  } catch (e) { /* 예시가 없어도 동작 */ }
}

// ── 사진 위 표시 ─────────────────────────────────────────────────
function center(polys) {
  let best = null, area = -1;
  for (const p of polys) {
    const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
    const a = (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
    if (a > area) { area = a; best = [(Math.max(...xs) + Math.min(...xs)) / 2, (Math.max(...ys) + Math.min(...ys)) / 2]; }
  }
  return best;
}
function drawOverlay() {
  const svg = $("overlay"), { width: W, height: H, shapes, result } = state;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const items = result.items || [];
  const r = Math.max(W, H) / 45;
  let html = "";
  if ($("show-part").checked) {
    for (const p of shapes.parts) for (const poly of p.polys) html += `<polygon class="part" points="${poly.join(" ")}"><title>${esc(p.name_ko)} ${p.conf}</title></polygon>`;
  }
  if ($("show-dmg").checked) {
    shapes.damages.forEach((polys, i) => {
      const cls = LV_CLASS[items[i]?.level] || "check";
      for (const poly of polys) html += `<polygon class="dmg ${cls}" data-i="${i}" points="${poly.join(" ")}"></polygon>`;
    });
    shapes.damages.forEach((polys, i) => {
      const c = center(polys); if (!c) return;
      const cls = LV_CLASS[items[i]?.level] || "check";
      html += `<g class="tag" data-i="${i}"><circle cx="${c[0]}" cy="${c[1]}" r="${r}" style="fill:var(--${cls})"></circle><text x="${c[0]}" y="${c[1]}" font-size="${r * 1.1}">${i + 1}</text></g>`;
    });
  }
  svg.innerHTML = html;
}
function highlight(i, on) { document.querySelectorAll(`#overlay .dmg[data-i="${i}"]`).forEach((p) => p.classList.toggle("hl", on)); }
$("show-dmg").addEventListener("change", drawOverlay);
$("show-part").addEventListener("change", drawOverlay);

// ── 2. 확인 질문 ─────────────────────────────────────────────────
function renderAsk() {
  const asks = state.result.asks;
  $("ask-form").innerHTML = asks.map((a) => {
    const opts = a.id === "size" ? OPTS.size : OPTS.yesno;
    const cur = state.answers[a.id] === undefined ? "null" : String(state.answers[a.id]);
    return `<div class="q"><p>${esc(a.q)}</p><div class="opts">${opts.map(([v, t]) =>
      `<label><input type="radio" name="${a.id}" value="${v}" ${v === cur ? "checked" : ""}><span>${t}</span></label>`).join("")}</div></div>`;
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
  const r = state.result, cls = LV_CLASS[r.level] || "undecided";
  const items = r.items || [];
  const answered = Object.entries(state.answers).filter(([, v]) => v !== null && v !== undefined);
  let h = `<div class="verdict ${cls}"><p class="lv">${esc(r.level)}</p><p>${esc(r.summary)}</p></div>`;
  if (r.reasons?.length && r.level !== "판정 불가") h += `<p class="muted">판정 이유: ${r.reasons.map(esc).join(" · ")}</p>`;
  if (items.length) {
    // 심한 판정 → 확신 높은 순으로 정렬, 처음 SHOW_N 개만 펼침 (번호는 사진 표시와 같게 유지)
    const RANK = { "수리 필요": 0, "점검 권장": 1, "운행 가능": 2 };
    const order = items.map((it, i) => i).sort((a, b) => (RANK[items[a].level] - RANK[items[b].level]) || (items[b].conf - items[a].conf));
    const SHOW_N = 5;
    const li = (i) => {
      const it = items[i], c = LV_CLASS[it.level];
      return `<li class="item" data-i="${i}"><div class="head"><span><span class="num ${c}">${i + 1}</span>${esc(it.part_ko)} · ${esc(it.type_ko)}</span>
        <span class="chip ${c}">${esc(it.level)}</span></div><div class="why">${esc(it.why)}</div>${it.law ? `<div class="law">근거: ${esc(it.law)}</div>` : ""}</li>`;
    };
    h += `<div class="sec">찾은 손상 ${items.length}곳 (심한 순, 번호는 사진 표시와 같음)</div><ul class="items">` + order.slice(0, SHOW_N).map(li).join("") + `</ul>`;
    if (order.length > SHOW_N) h += `<details class="more"><summary>나머지 ${order.length - SHOW_N}곳 보기</summary><ul class="items">${order.slice(SHOW_N).map(li).join("")}</ul></details>`;
  }
  for (const n of r.notes || []) h += `<div class="note">${esc(n)}</div>`;
  h += `<div class="sec">다음에 할 일</div><ul class="next">${(NEXT[r.level] || []).map((t) => `<li>${esc(t)}</li>`).join("")}</ul>`;
  h += `<div class="row">`;
  if (r.level === "수리 필요" || r.level === "점검 권장") h += `<a class="btn primary" href="${MAP_URL("자동차 정비소")}" target="_blank" rel="noopener">근처 정비소 찾기</a>`;
  h += `<button class="btn" id="save">결과 저장 (PDF)</button>`;
  if (state.result.asks?.length && r.level !== "판정 불가") h += `<button class="btn ghost" id="re-ask">질문 다시 답하기</button>`;
  h += `</div>`;
  if (r.asks?.length && r.level !== "판정 불가" && !answered.length) h += `<p class="fine">확인 질문에 답하면 판정이 더 정확해져요.</p>`;
  h += `<p class="fine">${esc(r.limit || "")}</p>`;
  h += `<details><summary>AI 분석 자세히 보기</summary>
    <table class="detail"><tr><th>#</th><th>손상</th><th>확신도</th><th>부위</th><th>크기</th><th>판정</th></tr>
    ${items.map((it, i) => `<tr><td>${i + 1}</td><td>${esc(it.type_ko)}</td><td>${it.conf.toFixed(2)} ${it.certain ? "(확실)" : "(낮음)"}</td>
      <td>${esc(it.part_ko)}</td><td>${esc(it.size_ko || "모름")}</td><td>${esc(it.level)}</td></tr>`).join("")}</table>
    <p class="fine">부위 인식: ${state.shapes.parts.map((p) => esc(p.name_ko) + " " + p.conf.toFixed(2)).join(", ") || "없음"}
    · 운전자 답: ${answered.map(([k, v]) => esc(k) + "=" + esc(v)).join(", ") || "없음"} · 분석 ${state.seconds}초</p>
    <p class="fine">손상 찾기: 검출기 2개 앙상블 + 작은 손상 보정 · 부위: 부위 분할 모델 · 판정: 자동차관리법 시행규칙 별표15 기반 규칙 (판정 모듈 v3)</p>
  </details>`;
  $("view-result").innerHTML = h;
  show("result");
  $("save").addEventListener("click", () => window.print());
  $("re-ask")?.addEventListener("click", renderAsk);
  document.querySelectorAll("#view-result .item").forEach((el) => {
    el.addEventListener("mouseenter", () => highlight(el.dataset.i, true));
    el.addEventListener("mouseleave", () => highlight(el.dataset.i, false));
  });
}

// ── 처음으로 ─────────────────────────────────────────────────────
function reset() {
  state = { id: null, width: 0, height: 0, shapes: null, result: null, answers: {}, seconds: 0 };
  $("photo").hidden = true; $("drop").hidden = false; $("img").removeAttribute("src"); $("overlay").innerHTML = "";
  show("idle");
}
$("reset").addEventListener("click", reset);
$("error-reset").addEventListener("click", reset);
loadSamples();
