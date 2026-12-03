/* 두올낫 SAM 수동 보정 편집기.
 * 화면 조작은 Colab에서 검증한 Multi-Box / Positive / Negative 개념을 그대로 사용.
 * 서버가 모델 추론, 마스크 검증 및 판정 반영을 맡는다.
 */
const samManual = (() => {
  const canvas = $("sam-canvas"), ctx = canvas.getContext("2d");
  const previewSvg = $("sam-preview-overlay");
  const picker = $("sam-box-select"), typePicker = $("sam-box-type");
  let boxes = [], active = -1, mode = "box", drag = null, draft = null;
  let version = 0, busy = false, previousView = "result";

  // 입력 내역은 사진 옆의 SAM 설정 카드 안에 표시한다.
  // HTML/CSS 파일을 바꾸지 않고 이 JS 한 파일만 교체할 수 있도록 생성한다.
  const promptPanel = document.createElement("section");
  promptPanel.className = "sam-prompt-panel";
  promptPanel.setAttribute("aria-label", "Box 및 Point 입력 목록");
  promptPanel.innerHTML = `
    <div class="sam-prompt-header">
      <strong>Box · Point 목록</strong>
      <span id="sam-prompt-count">Box 0개 · Point 0개</span>
    </div>
    <p class="sam-prompt-help">Box마다 손상 종류와 차량 부위(기존 14종)를 선택해 주세요. ×를 누르면 Box·Point를 개별 삭제할 수 있어요.</p>
    <div id="sam-prompt-items" class="sam-prompt-items" aria-live="polite"></div>`;
  document.querySelector("#view-sam .sam-modes").insertAdjacentElement("afterend", promptPanel);
  const promptItems = promptPanel.querySelector("#sam-prompt-items");
  const countEl = promptPanel.querySelector("#sam-prompt-count");
  // 차량 부위는 사용자가 직접 선택한다. SAM은 손상 영역 분할만 담당한다.
  const partOptions = [
    ["front_bumper", "앞범퍼"], ["rear_bumper", "뒷범퍼"],
    ["front_fender", "앞휀더"], ["rear_fender", "뒷휀더"],
    ["front_door", "앞문"], ["rear_door", "뒷문"],
    ["bonnet", "본넷"], ["trunk_lid", "트렁크"],
    ["rocker_panel", "사이드 하단(락커패널)"],
    ["head_lamp", "헤드램프"], ["rear_lamp", "리어램프"],
    ["side_mirror", "사이드미러"],
    ["front_wheel", "앞바퀴"], ["rear_wheel", "뒷바퀴"],
    ["unknown", "잘 모르겠음 (부위 미확인)"]
  ];
  // 위 목록에서 모든 Box를 선택할 수 있으므로 기존 중복 선택 메뉴는 감춘다.
  picker.hidden = true;
  const pickerLabel = document.querySelector('label[for="sam-box-select"]');
  if (pickerLabel) pickerLabel.hidden = true;
  const typeLabel = document.querySelector('label[for="sam-box-type"]');
  if (typeLabel) typeLabel.textContent = "선택한 Box의 손상 종류";

  if (!document.getElementById("sam-prompt-style")) {
    const style = document.createElement("style");
    style.id = "sam-prompt-style";
    style.textContent = `
      .sam-prompt-panel { margin-top: 15px; border: 1px solid #dce8f0; border-radius: 10px; background: #fbfdff; padding: 12px; }
      .sam-prompt-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
      .sam-prompt-header strong { font-size: 14px; color: #222; }
      .sam-prompt-header span { font-size: 11px; color: #64748b; white-space: nowrap; }
      .sam-prompt-help { margin: 6px 0 10px; color: #64748b; font-size: 11px; line-height: 1.5; }
      .sam-prompt-items { max-height: 308px; overflow-y: auto; display: grid; gap: 8px; padding-right: 2px; }
      .sam-prompt-empty { border: 1px dashed #cedae6; border-radius: 7px; padding: 17px 8px; color: #7a8795; background: white; font-size: 12px; text-align: center; }
      .sam-box-item { background: #fff; border: 1px solid #e4eaf0; border-radius: 8px; padding: 7px; }
      .sam-box-item.selected { border-color: #0277c0; box-shadow: 0 0 0 1px rgba(2,119,192,.13); }
      .sam-box-top { display: flex; align-items: center; gap: 6px; }
      .sam-box-focus { flex: 1; min-width: 0; border: 0; padding: 5px 4px; background: none; text-align: left; cursor: pointer; color: #334155; font-size: 12px; }
      .sam-box-focus strong { color: #0f172a; font-size: 13px; }
      .sam-box-item.selected .sam-box-focus strong { color: #02609e; }
      .sam-box-summary { display: block; margin-top: 1px; color: #64748b; font-size: 11px; }
      .sam-list-delete { flex: none; border: 1px solid #f4d6d8; background: white; color: #b4232c; border-radius: 6px; cursor: pointer; height: 27px; min-width: 27px; font-size: 17px; line-height: 1; }
      .sam-list-delete:hover { background: #fff0f1; }
      .sam-list-delete:focus-visible, .sam-box-focus:focus-visible { outline: 2px solid #0277c0; outline-offset: 2px; }
      .sam-point-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-top: 6px; }
      .sam-point-item { display: flex; align-items: center; min-width: 0; border-radius: 6px; background: #f6f8fb; padding: 3px 3px 3px 6px; gap: 3px; }
      .sam-point-dot { width: 8px; height: 8px; flex: none; border-radius: 50%; }
      .sam-point-dot.pos { background: #00b84d; }
      .sam-point-dot.neg { background: #e53935; }
      .sam-point-label { min-width: 0; flex: 1; color: #475569; font-size: 11px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
      .sam-point-item .sam-list-delete { width: 22px; min-width: 22px; height: 22px; font-size: 14px; border: 0; background: transparent; }
      .sam-point-item .sam-list-delete:hover { background: #fee2e2; }
      .sam-point-empty { font-size: 11px; color: #94a3b8; padding: 4px; }
      .sam-part-control { display: grid; grid-template-columns: auto minmax(0,1fr); align-items: center; gap: 6px; margin: 8px 0 2px; }
      .sam-part-control label { font-size: 11px; font-weight: 650; color: #475569; }
      .sam-part-select { width: 100%; min-width: 0; padding: 6px 4px; border-radius: 6px; border: 1px solid #d4deeb; color: #1e293b; background: white; font-size: 11px; }
      .sam-part-info { font-size: 11px; margin: 5px 0 3px; color: #667085; }
      .sam-part-info.warning { color: #b45309; font-weight: 600; }
      @media (max-width: 420px) { .sam-point-grid { grid-template-columns: 1fr; } }
      @media print { .sam-prompt-panel { display: none !important; } }
    `;
    document.head.appendChild(style);
  }

  function typeName(cls) {
    return Array.from(typePicker.options).find((o) => o.value === cls)?.textContent || cls;
  }
  function deletePoint(boxIndex, pointIndex) {
    if (busy || !boxes[boxIndex] || pointIndex < 0 || pointIndex >= boxes[boxIndex].points.length) return;
    boxes[boxIndex].points.splice(pointIndex, 1);
    boxes[boxIndex].labels.splice(pointIndex, 1);
    invalidate(); renderPromptList(); frame();
  }
  function deleteBox(boxIndex) {
    if (busy || boxIndex < 0 || boxIndex >= boxes.length) return;
    boxes.splice(boxIndex, 1);
    if (!boxes.length) active = -1;
    else if (active > boxIndex) active -= 1;
    else if (active === boxIndex) active = Math.min(boxIndex, boxes.length - 1);
    invalidate(); updatePicker(); frame();
  }
  function renderPromptList() {
    const oldScroll = promptItems.scrollTop;
    promptItems.replaceChildren();
    countEl.textContent = `Box ${boxes.length}개 · Point ${boxes.reduce((n, b) => n + b.points.length, 0)}개`;
    if (!boxes.length) {
      const empty = document.createElement("p");
      empty.className = "sam-prompt-empty";
      empty.textContent = "아직 지정한 영역이 없어요. 사진에서 Box를 그려 주세요.";
      promptItems.appendChild(empty);
      return;
    }
    boxes.forEach((b, i) => {
      const card = document.createElement("div");
      card.className = "sam-box-item" + (i === active ? " selected" : "");
      const top = document.createElement("div");
      top.className = "sam-box-top";
      const select = document.createElement("button");
      select.type = "button"; select.className = "sam-box-focus";
      select.setAttribute("aria-pressed", String(i === active));
      const head = document.createElement("strong");
      head.textContent = `Box ${i + 1} · ${typeName(b.cls)}`;
      const summary = document.createElement("span");
      summary.className = "sam-box-summary";
      summary.textContent = `포함 ${b.labels.filter((v) => v === 1).length}개 / 제외 ${b.labels.filter((v) => v === 0).length}개`;
      select.append(head, summary);
      select.addEventListener("click", () => {
        if (busy) return;
        active = i; updatePicker(); frame();
      });
      const remove = document.createElement("button");
      remove.type = "button"; remove.className = "sam-list-delete";
      remove.textContent = "×"; remove.title = `Box ${i + 1} 삭제`;
      remove.setAttribute("aria-label", `Box ${i + 1} 삭제`);
      remove.addEventListener("click", () => deleteBox(i));
      top.append(select, remove);
      card.appendChild(top);
      const partRow = document.createElement("div");
      partRow.className = "sam-part-control";
      const partLabel = document.createElement("label");
      partLabel.textContent = "차량 부위";
      const partSelect = document.createElement("select");
      partSelect.className = "sam-part-select";
      partSelect.setAttribute("aria-label", `Box ${i + 1} 차량 부위`);
      partSelect.add(new Option("차량 부위 선택 (필수)", ""));
      partSelect.options[0].disabled = true;
      for (const [code, label] of partOptions) partSelect.add(new Option(label, code));
      partSelect.value = b.part_override || "";
      partSelect.addEventListener("change", () => {
        if (busy) return;
        boxes[i].part_override = partSelect.value || null;
        invalidate(); renderPromptList(); frame();
      });
      partRow.append(partLabel, partSelect);
      card.appendChild(partRow);
      if (b.part_override === "unknown") {
        const note = document.createElement("p");
        note.className = "sam-part-info warning";
        note.textContent = "부위를 확인할 수 없어 안전상 '점검 권장' 이상으로 판정해요.";
        card.appendChild(note);
      }

      if (b.selected_part_info) {
        const partInfo = document.createElement("p");
        partInfo.className = "sam-part-info" + (b.selected_part_info.missing ? " warning" : "");
        partInfo.textContent = b.selected_part_info.text;
        card.appendChild(partInfo);
      }
      if (b.points.length) {
        const pointGrid = document.createElement("div");
        pointGrid.className = "sam-point-grid";
        let positives = 0, negatives = 0;
        b.points.forEach((p, j) => {
          const positive = b.labels[j] === 1;
          const num = positive ? ++positives : ++negatives;
          const label = `${positive ? "포함" : "제외"} 점 ${num}`;
          const item = document.createElement("div");
          item.className = "sam-point-item";
          const dot = document.createElement("span");
          dot.className = `sam-point-dot ${positive ? "pos" : "neg"}`;
          const name = document.createElement("span");
          name.className = "sam-point-label"; name.textContent = label;
          name.title = `${label} (${p[0]}, ${p[1]})`;
          const pointDelete = document.createElement("button");
          pointDelete.type = "button"; pointDelete.className = "sam-list-delete";
          pointDelete.textContent = "×"; pointDelete.title = `${label} 삭제`;
          pointDelete.setAttribute("aria-label", `Box ${i + 1} ${label} 삭제`);
          pointDelete.addEventListener("click", () => deletePoint(i, j));
          item.append(dot, name, pointDelete);
          pointGrid.appendChild(item);
        });
        card.appendChild(pointGrid);
      } else {
        const noPoints = document.createElement("p");
        noPoints.className = "sam-point-empty";
        noPoints.textContent = "Point 없음 · Box만으로 미리보기 가능";
        card.appendChild(noPoints);
      }
      promptItems.appendChild(card);
    });
    promptItems.scrollTop = oldScroll;
  }

  function status(text, error = false) {
    const el = $("sam-status");
    el.textContent = text;
    el.style.color = error ? "#b4232c" : "";
  }
  function invalidate() {
    version += 1; draft = null;
    boxes.forEach((b) => { b.selected_part_info = null; });
    previewSvg.innerHTML = "";
    previewSvg.setAttribute("hidden", "");
    $("sam-commit-btn").disabled = true;
  }
  function selectMode(value) {
    mode = value;
    document.querySelectorAll("[data-sam-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.samMode === mode);
    });
    status({ box: "사진에서 새 손상을 드래그해서 Box를 그려 주세요.",
             pos: "선택한 Box 안의 실제 손상을 클릭해 주세요 (+).",
             neg: "제외할 정상 영역을 클릭해 주세요 (−)." }[mode]);
  }
  function updatePicker() {
    picker.innerHTML = "";
    if (!boxes.length) {
      const opt = new Option("아직 Box가 없어요", "");
      picker.add(opt); typePicker.disabled = true;
    } else {
      boxes.forEach((b, i) => {
        picker.add(new Option(`Box ${i + 1} · ${typePicker.querySelector(`option[value="${b.cls}"]`)?.textContent || b.cls}`, String(i)));
      });
      if (active < 0 || active >= boxes.length) active = boxes.length - 1;
      picker.value = String(active);
      typePicker.disabled = false;
      typePicker.value = boxes[active].cls;
    }
    renderPromptList();
  }
  function at(e) {
    const rect = canvas.getBoundingClientRect();
    return [
      Math.round(Math.max(0, Math.min(canvas.width - 1, (e.clientX - rect.left) * canvas.width / rect.width))),
      Math.round(Math.max(0, Math.min(canvas.height - 1, (e.clientY - rect.top) * canvas.height / rect.height))),
    ];
  }
  function frame() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (canvas.hidden) return;
    const scale = Math.max(canvas.width, canvas.height);
    const thickness = Math.max(2, scale / 260);
    const radius = Math.max(5, scale / 170);
    boxes.forEach((b, i) => {
      const [x1, y1, x2, y2] = b.box;
      const color = i === active ? "#ffe15b" : "#00e0f0";
      ctx.strokeStyle = color; ctx.lineWidth = thickness;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.font = `bold ${Math.max(13, scale / 45)}px sans-serif`;
      ctx.fillStyle = color;
      ctx.fillText(`Box ${i + 1}`, x1 + 3, Math.max(17, y1 + scale / 45));
      b.points.forEach(([x, y], j) => {
        ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fillStyle = b.labels[j] === 1 ? "#00d950" : "#ff3737";
        ctx.fill(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = thickness / 2; ctx.stroke();
      });
    });
    if (drag?.box) {
      const [x1, y1, x2, y2] = drag.box;
      ctx.strokeStyle = "#ffe15b"; ctx.lineWidth = thickness;
      ctx.setLineDash([scale / 130, scale / 170]);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.setLineDash([]);
    }
  }
  function boxFrom(a, b) {
    return [Math.min(a[0], b[0]), Math.min(a[1], b[1]),
            Math.max(a[0], b[0]), Math.max(a[1], b[1])];
  }
  canvas.addEventListener("pointerdown", (e) => {
    if (canvas.hidden || busy) return;
    e.preventDefault();
    const p = at(e);
    if (mode === "box") {
      if (boxes.length >= 8) return status("한 번에 최대 8개의 Box를 추가할 수 있어요.", true);
      drag = { start: p, box: null };
      canvas.setPointerCapture(e.pointerId);
    } else if (active >= 0) {
      const b = boxes[active];
      if (b.points.length >= 40) return status("Box 하나에 점을 최대 40개까지 지정할 수 있어요.", true);
      b.points.push(p); b.labels.push(mode === "pos" ? 1 : 0);
      invalidate(); renderPromptList(); frame();
    } else status("먼저 Box를 하나 만들어 주세요.", true);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag || canvas.hidden) return;
    drag.box = boxFrom(drag.start, at(e)); frame();
  });
  function finishDrag(e) {
    if (!drag) return;
    const b = boxFrom(drag.start, at(e)); drag = null;
    if (b[2] - b[0] >= 4 && b[3] - b[1] >= 4) {
      boxes.push({ box: b, cls: "scratch", part_override: null, points: [], labels: [] });
      active = boxes.length - 1;
      invalidate(); updatePicker(); selectMode("box");
    }
    frame();
  }
  canvas.addEventListener("pointerup", finishDrag);
  canvas.addEventListener("pointercancel", () => { drag = null; frame(); });

  document.querySelectorAll("[data-sam-mode]").forEach((b) => b.addEventListener("click", () => selectMode(b.dataset.samMode)));
  picker.addEventListener("change", () => {
    active = Number(picker.value); updatePicker(); frame();
  });
  typePicker.addEventListener("change", () => {
    if (busy || active < 0) return;
    boxes[active].cls = typePicker.value;
    invalidate(); updatePicker(); frame();
  });
  $("sam-undo").addEventListener("click", () => {
    if (active >= 0 && boxes[active]?.points.length) {
      deletePoint(active, boxes[active].points.length - 1);
    }
  });
  $("sam-delete").addEventListener("click", () => deleteBox(active));
  function renderPreview(previews) {
    previewSvg.innerHTML = "";
    previewSvg.setAttribute("viewBox", `0 0 ${state.width} ${state.height}`);
    for (const item of previews) for (const poly of item.polys) {
      const elem = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
      elem.setAttribute("points", poly.map((p) => p.join(",")).join(" "));
      previewSvg.appendChild(elem);
    }
    previewSvg.removeAttribute("hidden");
  }
  function setBusy(value) {
    busy = value;
    $("sam-preview-btn").disabled = value;
    $("sam-commit-btn").disabled = value || !draft;
  }
  $("sam-preview-btn").addEventListener("click", async () => {
    if (busy) return;
    if (!boxes.length) return status("먼저 손상 Box를 그려 주세요.", true);
    const missingPart = boxes.map((b, i) => !b.part_override ? i + 1 : null).filter(Boolean);
    if (missingPart.length) return status(`Box ${missingPart.join(", ")}의 차량 부위를 선택하거나 '잘 모르겠음'을 선택해 주세요.`, true);
    if (boxes.some((b) => b.points.length && !b.labels.includes(1))) {
      return status("Point가 있는 Box에는 초록색 Positive 점도 하나 이상 필요해요.", true);
    }
    const currentVersion = version;
    invalidate();
    status("선택한 영역의 윤곽을 찾고 있어요...");
    setBusy(true);
    try {
      const j = await post("/api/sam/preview", { id: state.id, boxes });
      if (version !== currentVersion + 1) return;
      draft = j.preview_id;
      renderPreview(j.previews);
      j.previews.forEach((item, i) => {
        if (boxes[i]) boxes[i].selected_part_info = {
          missing: false,
          text: `직접 선택한 부위: ${item.part_ko}`
        };
      });
      renderPromptList();
      status(`${j.previews.length}개 영역을 주황색으로 표시했어요. 실제 손상에 해당하는 마스크만 판정에 추가하세요.`);
    } catch (e) { status(e.message, true); }
    finally { setBusy(false); }
  });
  $("sam-commit-btn").addEventListener("click", async () => {
    if (busy || !draft) return;
    setBusy(true);
    status("선택한 손상을 기존 결과에 추가해 다시 판정하고 있어요...");
    try {
      const j = await post("/api/sam/commit", { id: state.id, preview_id: draft, answers: state.answers });
      state.result = j.result; state.shapes = j.shapes;
      state.samAdded += j.added;
      exit();
      $("sam-notice").textContent = `직접 추가한 손상 ${state.samAdded}곳을 판정에 반영했어요. 점선 테두리는 사용자가 추가한 영역이에요.`;
      $("sam-notice").hidden = false;
      drawOverlay();
      if (j.result.asks?.length) renderAsk(); else renderResult();
    } catch (e) { status(e.message, true); }
    finally { setBusy(false); }
  });
  $("sam-cancel").addEventListener("click", () => {
    exit();
    if (previousView === "ask") renderAsk(); else renderResult();
  });
  async function enter() {
    if (!state.id) return;
    previousView = $("view-ask").hidden ? "result" : "ask";
    if (previousView === "ask") state.answers = collect();
    boxes = []; active = -1; drag = null; invalidate();
    canvas.width = state.width; canvas.height = state.height; canvas.hidden = false;
    previewSvg.setAttribute("hidden", "");   // 12/03: 이미 찾은 손상(overlay)은 숨기지 않고 그대로 보여 줌
    // SAM 편집 모드에서도 사진 아래 안내문은 계속 표시합니다.
    updatePicker(); selectMode("box"); frame(); setHead("직접 손상 추가"); show("sam");
    try {
      const r = await fetch("/api/sam/status");
      const s = await r.json();
      if (!s.ready && !canvas.hidden) status("직접 손상 추가에 필요한 모델 파일이 아직 없어요. models/sam2.1_t.pt 파일을 준비해 주세요.", true);
    } catch (e) { /* 미리보기 요청 때 다시 안내함 */ }
  }
  function exit() {
    canvas.hidden = true;
    previewSvg.setAttribute("hidden", ""); previewSvg.innerHTML = "";
    $("overlay").removeAttribute("hidden");
    boxes = []; active = -1; drag = null; draft = null;
    version += 1;
    updatePicker();
    $("sam-intro").hidden = $("sam-open").hidden;
  }
  updatePicker();
  return { enter, exit };
})();
