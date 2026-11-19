# -*- coding: utf-8 -*-
"""판정 단계 분석 — CarDD 공식 테스트셋 374장 전체.

검출 성능(Precision/Recall/mAP)은 공동 연구자 분석에서 이미 나왔다.
여기서는 그 뒤를 본다: 검출 오차가 손상 항목 수 · 면적 · 등급 · 수리 판정을
얼마나 뒤집는가. 논문의 AP 지표로는 측정되지 않는 항목들이다.

보정 계수는 앞 절반에서 정하고 뒤 절반에서 확인한다(과적합 방지).
"""
import json, os, sys, time, collections
import numpy as np
from ultralytics import YOLO

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
from maskutil import poly_areas  # noqa: E402  원본 해상도 넓이 계산
IMG = IMAGES["test"]
CONF, IOU_M = 0.25, 0.5
S_TH, L_TH = 128 ** 2, 256 ** 2
G1, G2 = 11.87, 28.78
CANON = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
REPAIR = {"crack": "교체·용접", "dent": "판금+도색", "scratch": "도색",
          "glass shatter": "교체", "lamp broken": "교체", "tire flat": "교체"}
PRIORITY = ["crack", "dent", "scratch"]

def norm(n): return n.replace("_", " ").strip().lower()
def grade(p): return 0 if p < G1 else (2 if p > G2 else 1)
GN = ["경미", "중간", "심각"]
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
files = sorted(f for f in os.listdir(IMG) if f.lower().endswith(".jpg"))

MODEL = sys.argv[1] if len(sys.argv) > 1 else "yolov8s"
PATHS = {"yolov8s": (WEIGHTS["yolov8s"], 1024), "yolo11x": (WEIGHTS["yolo11x"], 1280)}
path, imgsz = PATHS[MODEL]

print("모델 %s · 이미지 %d장 · conf %.2f · IoU %.2f" % (MODEL, len(files), CONF, IOU_M))
m = YOLO(path)
names = {i: norm(n) for i, n in m.names.items()}

t0 = time.time()
tally = collections.Counter()
percls = collections.defaultdict(collections.Counter)
conf_mat = collections.Counter()
pairs = []      # (정답면적, 예측면적, 클래스)
rows = []       # 이미지 단위
BATCH = 32
for i in range(0, len(files), BATCH):
    chunk = files[i:i+BATCH]
    res = m.predict([os.path.join(IMG, f) for f in chunk], imgsz=imgsz, conf=CONF,
                    verbose=False, device="cpu")
    for f, r in zip(chunk, res):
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
                          "conf": float(cf[k]), "area": areas[k], "used": False})
        for p_ in sorted(P, key=lambda z: -z["conf"]):
            best, bi = 0., -1
            for gi, g in enumerate(G):
                if g["used"]: continue
                v = iou(p_["box"], g["box"])
                if v > best: best, bi = v, gi
            if best >= IOU_M:
                g = G[bi]; g["used"] = p_["used"] = True
                if g["cls"] == p_["cls"]:
                    tally["정탐"] += 1; percls[g["cls"]]["정탐"] += 1
                    pairs.append((g["area"], p_["area"], g["cls"]))
                else:
                    tally["오분류"] += 1; percls[g["cls"]]["오분류"] += 1
                    conf_mat[(g["cls"], p_["cls"])] += 1
        for g in G:
            if not g["used"]: tally["미검출"] += 1; percls[g["cls"]]["미검출"] += 1
        for p_ in P:
            if not p_["used"]: tally["허위검출"] += 1; percls[p_["cls"]]["허위검출"] += 1

        def verdict(items):
            if not items: return 0, 0., -1, "-"
            ratio = sum(x["area"] for x in items) / (W * H) * 100
            kinds = {x["cls"] for x in items}
            sev = next((c for c in PRIORITY if c in kinds), sorted(kinds)[0])
            return len(items), ratio, grade(ratio), REPAIR.get(sev, "-")
        gn, gr, gg, gd = verdict([{"cls": g["cls"], "area": g["area"]} for g in G])
        pn, pr, pg, pd = verdict([{"cls": p_["cls"], "area": p_["area"]} for p_ in P])
        rows.append(dict(f=f, gn=gn, gr=gr, gg=gg, gd=gd, pn=pn, pr=pr, pg=pg, pd=pd))
    sys.stdout.write("\r  %d/%d  (%.0f초)" % (min(i+BATCH, len(files)), len(files), time.time()-t0))
    sys.stdout.flush()
print("\n  추론 %.0f초 (장당 %.2f초)" % (time.time()-t0, (time.time()-t0)/len(files)))

out = dict(model=MODEL, n_img=len(files), conf=CONF, iou=IOU_M,
           tally=dict(tally), percls={k: dict(v) for k, v in percls.items()},
           confusion={"%s->%s" % k: v for k, v in conf_mat.items()},
           pairs=[[a, b, c] for a, b, c in pairs], rows=rows)
json.dump(out, open(os.path.join(RESULTS, "analyze374_%s.json" % MODEL), "w", encoding="utf-8"),
          ensure_ascii=False)
print("저장: analyze374_%s.json" % MODEL)
