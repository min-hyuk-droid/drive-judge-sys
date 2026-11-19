# -*- coding: utf-8 -*-
"""실패 사례 원인 분석 — CarDD 공식 테스트셋 374장.

구조
  결과 유형(미탐 / 오분류 / 오탐)은 이미 세었다.
  여기서는 각 결과의 '원인'을 측정 가능한 값으로 분류한다.

미탐의 원인 후보
  작은 크기      정답 면적 < 128^2
  얇고 긴 형태   원형도 = 4*pi*면적 / 둘레^2  (원이면 1, 가늘수록 0)
  경계 흐림      마스크 외곽선을 따라 잰 밝기 기울기 (낮으면 흐림)
  중첩           같은 이미지의 다른 정답과 겹침

오탐의 원인 후보
  경계 어긋남    어떤 정답과 IoU 0.1~0.5 — 찾긴 했으나 매칭 실패
  중복 검출      이미 매칭된 정답과 겹침 — 하나를 여럿으로 쪼갬
  반사광 의심    예측 영역이 밝고 채도가 낮음
  완전 오검출    어떤 정답과도 겹치지 않음

차량 색상·촬영 각도 메타데이터로 반사광 가설을 함께 검증한다.
"""
import json, os, sys, time, collections
import numpy as np
import cv2
import pandas as pd
from ultralytics import YOLO

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
IMG = IMAGES["test"]
CONF, IOU_M = 0.25, 0.5
S_TH = 128 ** 2
COMPACT_TH = 0.25          # 이보다 낮으면 '얇고 긴' 형태로 본다
MODEL = sys.argv[1] if len(sys.argv) > 1 else "yolov8s"
PATHS = {"yolov8s": (WEIGHTS["yolov8s"], 1024), "yolo11x": (WEIGHTS["yolo11x"], 1280)}
path, imgsz = PATHS[MODEL]
CANON = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
HARD = {"dent", "scratch", "crack"}

def norm(n): return n.replace("_", " ").strip().lower()
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0., ix2 - ix1), max(0., iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.

# ── 정답 ──────────────────────────────────────────────────
gt = json.load(open(os.path.join(ANN, "instances_test2017.json"), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in gt["categories"]}
byname = {im["file_name"]: im for im in gt["images"]}
anns = collections.defaultdict(list)
for a in gt["annotations"]:
    anns[a["image_id"]].append(a)

meta = pd.read_excel(os.path.join(ANN, "image_info.xlsx"))
meta.columns = [c.strip() for c in meta.columns]
COLOR = dict(zip(meta.file_name, meta["color"]))
ANGLE = dict(zip(meta.file_name, meta["shooting angle"]))

files = sorted(f for f in os.listdir(IMG) if f.lower().endswith(".jpg"))
print("모델 %s · %d장 · conf %.2f · IoU %.2f" % (MODEL, len(files), CONF, IOU_M))

def poly_metrics(seg, W, H, gray):
    """원형도와 경계 대비를 잰다."""
    pts = np.array([[seg[i], seg[i+1]] for i in range(0, len(seg) - 1, 2)], dtype=np.float32)
    if len(pts) < 3:
        return None, None
    area = cv2.contourArea(pts)
    per = cv2.arcLength(pts, True)
    compact = (4 * np.pi * area / (per * per)) if per > 0 else None
    # 외곽선 위 점들의 밝기 기울기
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    vals = []
    step = max(1, len(pts) // 60)
    for (x, y) in pts[::step]:
        xi, yi = int(round(x)), int(round(y))
        if 1 <= xi < W - 1 and 1 <= yi < H - 1:
            vals.append(float(mag[yi-1:yi+2, xi-1:xi+2].max()))
    return compact, (float(np.mean(vals)) if vals else None)

m = YOLO(path)
names = {i: norm(n) for i, n in m.names.items()}

FN, FP, MC = [], [], []      # 미탐 / 오탐 / 오분류
t0 = time.time()
for i in range(0, len(files), 16):
    chunk = files[i:i+16]
    res = m.predict([os.path.join(IMG, f) for f in chunk], imgsz=imgsz, conf=CONF,
                    verbose=False, device="cpu")
    for f, r in zip(chunk, res):
        im = byname[f]; W, H = im["width"], im["height"]
        bgr = cv2.imread(os.path.join(IMG, f))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        img_v, img_s = float(hsv[:, :, 2].mean()), float(hsv[:, :, 1].mean())
        img_grad = float(np.sqrt(cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3)**2 +
                                 cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)**2).mean())

        G = []
        for a in anns[im["id"]]:
            x, y, w_, h_ = a["bbox"]
            G.append(dict(cls=cats[a["category_id"]], box=[x, y, x+w_, y+h_],
                          area=a["area"], seg=a.get("segmentation", [[]])[0], used=False))
        P = []
        if r.boxes is not None and len(r.boxes) and r.masks is not None:
            xy = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            for k in range(len(xy)):
                P.append(dict(cls=names[cl[k]], box=xy[k].tolist(), conf=float(cf[k]),
                              mi=k, used=False))

        for p in sorted(P, key=lambda z: -z["conf"]):
            best, bi = 0., -1
            for gi, g in enumerate(G):
                if g["used"]: continue
                v = iou(p["box"], g["box"])
                if v > best: best, bi = v, gi
            if best >= IOU_M:
                g = G[bi]; g["used"] = True; p["used"] = True
                if g["cls"] != p["cls"]:
                    MC.append(dict(file=f, gt=g["cls"], pred=p["cls"], area=g["area"]))

        # ── 정답 전체를 기록한다 (찾은 것과 놓친 것을 비교하기 위해) ──
        for gi, g in enumerate(G):
            comp, grad = poly_metrics(g["seg"], W, H, gray) if g["seg"] else (None, None)
            ov = any(gj != gi and iou(g["box"], G[gj]["box"]) > 0.05 for gj in range(len(G)))
            FN.append(dict(file=f, cls=g["cls"], area=g["area"], found=bool(g["used"]),
                           compact=comp, grad=grad, img_grad=img_grad,
                           overlap=bool(ov), n_gt=len(G),
                           color=COLOR.get(f), angle=ANGLE.get(f)))

        # ── 오탐 원인 ──
        for p in P:
            if p["used"]: continue
            best, matched = 0., False
            for g in G:
                v = iou(p["box"], g["box"])
                if v > best: best, matched = v, g["used"]
            x1, y1, x2, y2 = [int(max(0, v)) for v in p["box"]]
            x2, y2 = min(W, x2), min(H, y2)
            if x2 > x1 and y2 > y1:
                roi = hsv[y1:y2, x1:x2]
                pv, ps = float(roi[:, :, 2].mean()), float(roi[:, :, 1].mean())
            else:
                pv = ps = None
            FP.append(dict(file=f, cls=p["cls"], conf=p["conf"], best_iou=float(best),
                           near_used=bool(matched), v=pv, s=ps, img_v=img_v, img_s=img_s,
                           color=COLOR.get(f), angle=ANGLE.get(f)))
    sys.stdout.write("\r  %d/%d (%.0f초)" % (min(i+16, len(files)), len(files), time.time()-t0))
    sys.stdout.flush()
print()

json.dump(dict(model=MODEL, gt=FN, fp=FP, mc=MC),
          open(os.path.join(RESULTS, "failure_%s.json" % MODEL), "w", encoding="utf-8"),
          ensure_ascii=False)
print("정답 %d(놓친 것 %d) · 오탐 %d · 오분류 %d  ->  failure_%s.json"
      % (len(FN), sum(1 for x in FN if not x["found"]), len(FP), len(MC), MODEL))
