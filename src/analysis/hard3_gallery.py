# -*- coding: utf-8 -*-
"""실패 유형별 사례 모음 그림 — hard3_failure.py 결과를 눈으로 확인하기 위한 것.

사용
    python src/analysis/hard3_gallery.py <split> <cache 이름>

정답 외곽선 초록 · 예측(신뢰도 >= 0.25) 빨강 · 버려진 예측(< 0.25) 주황 점선 대신 얇은 주황.
유형·손상 종류마다 무작위 8건(시드 고정), 정답 주변을 잘라 붙인다.
그림에는 CarDD 이미지가 들어가므로 results/figures/ 아래에 두고 저장소에 올리지 않는다.
"""
import json, os, sys, collections
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
CACHE_NAME = sys.argv[2] if len(sys.argv) > 2 else "cache_%s_640" % SPLIT
TYPES = ["완전 미탐", "확신 부족", "경계 부정확", "다른 유형에 덮임", "뭉침", "유형 혼동", "정탐"]
TYPE_EN = {"완전 미탐": "miss", "확신 부족": "lowconf", "경계 부정확": "boundary",
           "뭉침": "merged", "다른 유형에 덮임": "covered_other", "유형 혼동": "confused", "정탐": "tp"}
HARD = ["dent", "scratch", "crack"]
K, CELL = 8, 300
OUT = os.path.join(FIGURES, "hard3_" + CACHE_NAME)
os.makedirs(OUT, exist_ok=True)

res = json.load(open(os.path.join(RESULTS, "hard3_%s.json" % CACHE_NAME), encoding="utf-8"))
gt_j = json.load(open(os.path.join(ANN, "instances_%s2017.json" % SPLIT), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in gt_j["categories"]}
ann = {a["id"]: a for a in gt_j["annotations"]}
per_img = collections.defaultdict(list)
for a in gt_j["annotations"]:
    per_img[a["image_id"]].append(a)
fid = {im["file_name"]: im["id"] for im in gt_j["images"]}
cache = json.load(open(os.path.join(CACHE, CACHE_NAME + ".json"), encoding="utf-8"))
rng = np.random.default_rng(0)


def poly(p): return np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32)


def tile(r):
    img = cv2.imdecode(np.fromfile(os.path.join(IMAGES[SPLIT], r["file"]), np.uint8), cv2.IMREAD_COLOR)  # 한글 경로
    for p in cache.get(r["file"], []):
        if p[1] < 0.25 and p[0] == r["cls"]:
            cv2.polylines(img, [poly(p[3])], True, (0, 165, 255), 2)
    for p in cache.get(r["file"], []):
        if p[1] >= 0.25:
            cv2.polylines(img, [poly(p[3])], True, (0, 0, 255), 3)
    for a in per_img[fid[r["file"]]]:
        col = (0, 255, 0) if a["id"] == r["id"] else (0, 120, 0)
        for s in a["segmentation"]:
            cv2.polylines(img, [poly(s)], True, col, 3 if a["id"] == r["id"] else 1)
    x, y, w, h = r["bbox"]; H, W = img.shape[:2]
    m = max(w, h) * 0.8 + 40
    x1, y1 = int(max(0, x - m)), int(max(0, y - m)); x2, y2 = int(min(W, x + w + m)), int(min(H, y + h + m))
    crop = img[y1:y2, x1:x2]
    s = CELL / max(crop.shape[:2]); crop = cv2.resize(crop, None, fx=s, fy=s)
    canvas = np.full((CELL + 22, CELL, 3), 255, np.uint8)
    canvas[:crop.shape[0], :crop.shape[1]] = crop
    txt = "%s  %.0fpx2" % (r["file"], r["area"])
    if "as" in r: txt += " ->%s" % r["as"]
    if "conf" in r: txt += " c%.2f" % r["conf"]
    cv2.putText(canvas, txt, (4, CELL + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return canvas


made = 0
for cls in HARD:
    for t in TYPES:
        rs = [r for r in res["gt"] if r["cls"] == cls and r["type"] == t]
        if not rs: continue
        pick = [rs[i] for i in sorted(rng.choice(len(rs), min(K, len(rs)), replace=False))]
        tiles = [tile(r) for r in pick]
        while len(tiles) % 4: tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imencode(".jpg", np.vstack(rows))[1].tofile(os.path.join(OUT, "%s_%s.jpg" % (cls, TYPE_EN[t])))
        made += 1
print("그림 %d장 -> %s" % (made, OUT))
