# -*- coding: utf-8 -*-
"""놓친 '작은 손상'(128² 미만)만 모아 보는 그림.

사용
    python src/analysis/small_miss_gallery.py <split> <캐시 이름> [장수=24]

hard3_failure.py 결과에서 작은 손상 중 완전 미탐·확신 부족을 무작위로 골라,
정답 주변을 넉넉히(주변 맥락이 보이게) 잘라 붙인다. 번호를 붙여 사람이 하나씩 판정할 수 있게 한다.
정답 초록 · 예측(>=0.25) 빨강 · 같은 유형 저신뢰 예측(<0.25) 주황.
결과: results/figures/small_miss_<캐시>/ (CarDD 이미지 포함 — 저장소에 올리지 않음)
"""
import json, os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT, CN = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 24
CELL = 360
res = json.load(open(os.path.join(RESULTS, "hard3_%s.json" % CN), encoding="utf-8"))
gt = json.load(open(os.path.join(ANN, "instances_%s2017.json" % SPLIT), encoding="utf-8"))
ann = {a["id"]: a for a in gt["annotations"]}
cache = json.load(open(os.path.join(CACHE, CN + ".json")))
rng = np.random.default_rng(7)
OUT = os.path.join(FIGURES, "small_miss_" + CN); os.makedirs(OUT, exist_ok=True)

pool = [r for r in res["gt"] if r["cls"] in ("dent", "scratch", "crack") and r["small"]
        and r["type"] in ("완전 미탐", "확신 부족")]
pick = [pool[i] for i in sorted(rng.choice(len(pool), min(K, len(pool)), replace=False))]


def poly(p): return np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32)


tiles, rows = [], []
for n, r in enumerate(pick, 1):
    img = cv2.imdecode(np.fromfile(os.path.join(IMAGES[SPLIT], r["file"]), np.uint8), cv2.IMREAD_COLOR)
    clean = img.copy()
    for p in cache.get(r["file"], []):
        if p[0] == r["cls"] and p[1] < 0.25: cv2.polylines(img, [poly(p[3])], True, (0, 165, 255), 1)
        if p[1] >= 0.25: cv2.polylines(img, [poly(p[3])], True, (0, 0, 255), 2)
    for s in ann[r["id"]]["segmentation"]: cv2.polylines(img, [poly(s)], True, (0, 255, 0), 2)
    x, y, w, h = r["bbox"]; H, W = img.shape[:2]; m = max(w, h) * 2 + 60
    x1, y1, x2, y2 = int(max(0, x - m)), int(max(0, y - m)), int(min(W, x + w + m)), int(min(H, y + h + m))
    # 왼쪽: 표시 없는 원본(사람 눈으로 손상이 보이는지), 오른쪽: 표시
    pair = [clean[y1:y2, x1:x2], img[y1:y2, x1:x2]]
    half = []
    for c in pair:
        s = (CELL // 2) / max(c.shape[:2]); c = cv2.resize(c, None, fx=s, fy=s)
        cv = np.full((CELL // 2, CELL // 2, 3), 255, np.uint8); cv[:c.shape[0], :c.shape[1]] = c; half.append(cv)
    t = np.full((CELL // 2 + 22, CELL, 3), 255, np.uint8); t[:CELL // 2] = np.hstack(half)
    cv2.putText(t, "#%d %s %s %.0fpx2" % (n, r["cls"], "lowconf" if r["type"] == "확신 부족" else "miss", r["area"]),
                (4, CELL // 2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    tiles.append(t); rows.append(dict(n=n, file=r["file"], id=r["id"], cls=r["cls"], type=r["type"], area=r["area"]))
for i in range(0, len(tiles), 12):
    grp = tiles[i:i + 12]
    while len(grp) % 3: grp.append(np.full_like(tiles[0], 255))
    img = np.vstack([np.hstack(grp[j:j + 3]) for j in range(0, len(grp), 3)])
    cv2.imencode(".jpg", img)[1].tofile(os.path.join(OUT, "page%d.jpg" % (i // 12 + 1)))
json.dump(rows, open(os.path.join(OUT, "list.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("작은 손상 놓친 것 %d개 중 %d개 -> %s" % (len(pool), len(pick), OUT))
