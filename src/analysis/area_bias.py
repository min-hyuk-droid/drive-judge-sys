# -*- coding: utf-8 -*-
"""면적 과소추정이 '작은 손상'에 몰려 있는가를 확인한다.

'작은 것만 SOD로 다시 본다'는 계획의 전제가 맞는지 보는 것이 목적이다.
전제가 틀리면 대상 선정 기준을 바꿔야 한다.

정답과 짝지어진 것(정탐)만 대상으로, 인스턴스 단위로 예측면적/정답면적을 잰다.
"""
import json, os, collections
import numpy as np
from ultralytics import YOLO

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
from maskutil import poly_areas  # noqa: E402  원본 해상도 넓이 계산
IMG = IMAGES["test"]
CONF, IOU_M = 0.25, 0.5
S_TH, L_TH = 128 ** 2, 256 ** 2

def norm(n): return n.replace("_", " ").strip().lower()
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0., ix2 - ix1), max(0., iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.

gt = json.load(open(os.path.join(ANN, "instances_test2017.json"), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in gt["categories"]}
byname = {im["file_name"]: im for im in gt["images"]}
anns = collections.defaultdict(list)
for a in gt["annotations"]:
    anns[a["image_id"]].append(a)
files = sample28()

for tag, path, sz in [("yolo11x", WEIGHTS["yolo11x"], 1280),
                      ("yolov8s", WEIGHTS["yolov8s"], 1024)]:
    m = YOLO(path)
    names = {i: norm(n) for i, n in m.names.items()}
    res = m.predict([os.path.join(IMG, f) for f in files], imgsz=sz, conf=CONF,
                    verbose=False, device="cpu")
    pairs = []       # (정답면적, 비율, 클래스)
    for f, r in zip(files, res):
        im = byname[f]; W, H = im["width"], im["height"]
        G = [{"cls": cats[a["category_id"]],
              "box": [a["bbox"][0], a["bbox"][1], a["bbox"][0]+a["bbox"][2], a["bbox"][1]+a["bbox"][3]],
              "area": a["area"], "used": False} for a in anns[im["id"]]]
        P = []
        if r.boxes is not None and len(r.boxes) and r.masks is not None:
            xy = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            areas = poly_areas(r, W, H)  # 정정사항.md 1절
            for k in range(len(xy)):
                P.append({"cls": names[cl[k]], "box": xy[k].tolist(),
                          "conf": float(cf[k]), "area": areas[k]})
        for p in sorted(P, key=lambda z: -z["conf"]):
            best, bi = 0., -1
            for gi, g in enumerate(G):
                if g["used"]: continue
                v = iou(p["box"], g["box"])
                if v > best: best, bi = v, gi
            if best >= IOU_M:
                g = G[bi]; g["used"] = True
                if g["cls"] == p["cls"]:
                    pairs.append((g["area"], p["area"] / max(g["area"], 1e-9), g["cls"]))

    ga = np.array([x[0] for x in pairs]); rt = np.array([x[1] for x in pairs])
    cl = np.array([x[2] for x in pairs])
    print("=" * 70)
    print("[%s]  정탐으로 짝지어진 인스턴스 %d건" % (tag, len(pairs)))
    print("=" * 70)
    print("  정답 크기별 예측/정답 면적비")
    print("   %-26s %5s %9s %9s %9s" % ("구간", "건수", "중앙값", "평균", "과소비율"))
    bins = [("small   (<128²=16,384)", ga < S_TH),
            ("medium  (16,384~65,536)", (ga >= S_TH) & (ga <= L_TH)),
            ("large   (>256²=65,536)", ga > L_TH)]
    for lab, msk in bins:
        if msk.sum() == 0:
            print("   %-26s %5d  (표본 없음)" % (lab, 0)); continue
        r_ = rt[msk]
        print("   %-26s %5d %9.2f %9.2f %8.0f%%"
              % (lab, msk.sum(), np.median(r_), r_.mean(), (r_ < 1).mean() * 100))
    print()
    print("  클래스별")
    print("   %-16s %5s %9s %9s" % ("클래스", "건수", "중앙값", "과소비율"))
    for c in ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]:
        msk = cl == c
        if msk.sum() == 0: continue
        r_ = rt[msk]
        print("   %-16s %5d %9.2f %8.0f%%" % (c, msk.sum(), np.median(r_), (r_ < 1).mean() * 100))
    print()
    # 크기와 비율의 상관
    if len(ga) > 3:
        lg = np.log10(np.maximum(ga, 1))
        cc = np.corrcoef(lg, rt)[0, 1]
        print("  정답 크기(log) vs 면적비 상관계수: %+.3f" % cc)
        print("  -> 0에 가까우면 '작은 것일수록 더 줄어든다'는 전제가 성립하지 않는다")
    print()
