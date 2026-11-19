# -*- coding: utf-8 -*-
"""공개 CarDD 가중치로 추론하고 정답과 대조한다.

목적
  1. 모델 출력이 실제로 어떻게 생겼는지 확인 (API 응답 설계 입력)
  2. 오류를 네 갈래로 분류 — 정탐 / 오분류 / 미검출 / 허위검출
  3. 판정 단계(부품 수·등급)가 예측으로도 계산되는지 확인

주의
  - 두 가중치의 클래스 번호 순서가 서로 다르다. 반드시 이름으로 맞춘다.
  - 이 가중치들은 출처와 학습 분할이 불확실하다. 여기 숫자는 '눈으로 보는 용도'이며
    정식 성능 수치가 아니다. 정식 측정은 논문 공식 분할로 직접 학습한 뒤에 한다.
"""
import json, os, sys, time, collections
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
from maskutil import poly_areas  # noqa: E402  원본 해상도 넓이 계산
IMG = IMAGES["test"]
CONF = 0.25
IOU_MATCH = 0.5

# CarDD 표준 이름 (어노테이션 파일 기준)
CANON = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
def norm(n):
    return n.replace("_", " ").strip().lower()

# ── 정답 읽기 ─────────────────────────────────────────────
gt_json = json.load(open(os.path.join(ANN, "instances_test2017.json"), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in gt_json["categories"]}
by_name = {im["file_name"]: im for im in gt_json["images"]}
anns = collections.defaultdict(list)
for a in gt_json["annotations"]:
    anns[a["image_id"]].append(a)

files = sample28()
print("대상 이미지 %d장 · 신뢰도 임계 %.2f · 매칭 IoU %.1f" % (len(files), CONF, IOU_MATCH))

def xyxy_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

# ── 등급·판정 규칙 (논문 근거) ────────────────────────────
REPAIR = {"crack": "교체·용접", "dent": "판금+도색", "scratch": "도색",
          "glass shatter": "교체", "lamp broken": "교체", "tire flat": "교체"}
PRIORITY = ["crack", "dent", "scratch"]        # 논문 III-B 우선순위
G1, G2 = 11.87, 28.78                          # 차량 단위 총 손상 면적 비율 경계(%)
def grade(ratio_pct):
    return "경미" if ratio_pct < G1 else ("심각" if ratio_pct > G2 else "중간")

from ultralytics import YOLO

MODELS = [("yolo11x", WEIGHTS["yolo11x"], 1280),
          ("yolov8s", WEIGHTS["yolov8s"], 1024)]

allout = {}
for tag, path, imgsz in MODELS:
    print("\n" + "=" * 78)
    print("모델 %s  (imgsz=%d)" % (tag, imgsz))
    print("=" * 78)
    m = YOLO(path)
    names = {i: norm(n) for i, n in m.names.items()}

    t0 = time.time()
    res = m.predict([os.path.join(IMG, f) for f in files],
                    imgsz=imgsz, conf=CONF, verbose=False, device="cpu")
    el = time.time() - t0
    print("추론 %d장 %.1f초 (장당 %.2f초, CPU)" % (len(files), el, el / len(files)))

    tally = collections.Counter()
    percls = collections.defaultdict(collections.Counter)
    confusion = collections.Counter()
    rows = []

    for f, r in zip(files, res):
        im = by_name[f]
        W, H = im["width"], im["height"]
        G = [{"cls": cats[a["category_id"]], "box": [a["bbox"][0], a["bbox"][1],
              a["bbox"][0]+a["bbox"][2], a["bbox"][1]+a["bbox"][3]],
              "area": a["area"], "used": False} for a in anns[im["id"]]]

        P = []
        if r.boxes is not None and len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            mask_area = None
            if r.masks is not None:
                mask_area = poly_areas(r, W, H)  # 정정사항.md 1절
            for k in range(len(xy)):
                P.append({"cls": names[cl[k]], "box": xy[k].tolist(), "conf": float(cf[k]),
                          "area": mask_area[k] if mask_area else
                                  float((xy[k][2]-xy[k][0])*(xy[k][3]-xy[k][1])),
                          "used": False})

        # 신뢰도 높은 예측부터 정답과 짝짓기
        for p in sorted(P, key=lambda z: -z["conf"]):
            best, bi = 0.0, -1
            for gi, g in enumerate(G):
                if g["used"]:
                    continue
                v = xyxy_iou(p["box"], g["box"])
                if v > best:
                    best, bi = v, gi
            if best >= IOU_MATCH:
                g = G[bi]; g["used"] = True; p["used"] = True
                if g["cls"] == p["cls"]:
                    tally["정탐"] += 1; percls[g["cls"]]["정탐"] += 1
                else:
                    tally["오분류"] += 1; percls[g["cls"]]["오분류"] += 1
                    confusion[(g["cls"], p["cls"])] += 1
            # 짝 없으면 아래에서 허위검출로 셈
        for g in G:
            if not g["used"]:
                tally["미검출"] += 1; percls[g["cls"]]["미검출"] += 1
        for p in P:
            if not p["used"]:
                tally["허위검출"] += 1; percls[p["cls"]]["허위검출"] += 1

        # 판정 단계 — 정답 기준 vs 예측 기준
        def verdict(items):
            if not items:
                return 0, 0.0, "-", "-"
            tot = sum(i["area"] for i in items)
            ratio = tot / (W * H) * 100
            kinds = {i["cls"] for i in items}
            sev = next((c for c in PRIORITY if c in kinds), None)
            if sev is None:
                sev = sorted(kinds)[0]
            return len(items), ratio, grade(ratio), REPAIR[sev]

        gn, gr, gg, gd = verdict([{"cls": g["cls"], "area": g["area"]} for g in G])
        pn, pr, pg, pd = verdict([{"cls": p["cls"], "area": p["area"]} for p in P])
        rows.append((f, gn, gr, gg, gd, pn, pr, pg, pd))

    allout[tag] = dict(tally=tally, percls=percls, confusion=confusion, rows=rows,
                       sec=el / len(files))

    tot = sum(tally.values())
    print("\n[오류 갈래]  총 %d건" % tot)
    for k in ["정탐", "오분류", "미검출", "허위검출"]:
        print("   %-6s %4d  %5.1f%%  %s" % (k, tally[k], tally[k] / tot * 100,
                                            "#" * int(tally[k] / tot * 46)))

    print("\n[클래스별]")
    print("   %-14s %6s %6s %6s %8s %8s" % ("클래스", "정탐", "오분류", "미검출", "허위검출", "정답수"))
    for c in CANON:
        d = percls[c]
        ngt = d["정탐"] + d["오분류"] + d["미검출"]
        print("   %-14s %6d %6d %6d %8d %8d" % (c, d["정탐"], d["오분류"], d["미검출"],
                                                d["허위검출"], ngt))
    if confusion:
        print("\n[혼동 — 정답 → 예측]")
        for (a, b), n in confusion.most_common(8):
            print("   %-14s -> %-14s %3d" % (a, b, n))

    print("\n[판정 단계 — 정답 기준 vs 예측 기준]")
    print("   %-12s %s" % ("", "부품수      총면적%      등급        수리방식"))
    diff_parts = diff_grade = 0
    for (f, gn, gr, gg, gd, pn, pr, pg, pd) in rows:
        mk = ""
        if gn != pn: diff_parts += 1; mk += "부품≠ "
        if gg != pg: diff_grade += 1; mk += "등급≠ "
        print("   %-12s 정답 %2d / %5.1f%% / %-3s / %-9s   예측 %2d / %5.1f%% / %-3s / %-9s  %s"
              % (f, gn, gr, gg, gd, pn, pr, pg, pd, mk))
    print("\n   부품 수 불일치 %d/%d (%.0f%%) · 등급 불일치 %d/%d (%.0f%%)"
          % (diff_parts, len(rows), diff_parts / len(rows) * 100,
             diff_grade, len(rows), diff_grade / len(rows) * 100))

json.dump({k: {"tally": dict(v["tally"]),
               "percls": {a: dict(b) for a, b in v["percls"].items()},
               "confusion": {"%s->%s" % k2: n for k2, n in v["confusion"].items()},
               "rows": v["rows"], "sec_per_img": v["sec"]}
           for k, v in allout.items()},
          open(os.path.join(RESULTS_SAMPLE, "infer_results.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n-> infer_results.json 저장")
