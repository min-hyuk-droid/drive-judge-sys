# -*- coding: utf-8 -*-
"""덴트 깊이 — AI(Claude) 라벨링용 확대 사진 묶음 만들기

왜   2,543개를 사람이 모두 라벨하는 대신 Claude 가 사진을 보고 라벨하고,
     사람은 공통 200개만 라벨해 둘의 일치도(카파)로 AI 라벨을 검증한다 (agreement.py 성민혁 claude).
출력 results/figures/label_sheets/sheet_<시작번호>.jpg — 12개씩 (4×3), 칸마다 순번 · 확대 사진(빨간 선 = 정답 덴트)
     로컬 전용 (CarDD 사진 포함, 공개 금지)
사용 python src/label/make_label_sheets.py <시작> <끝>   (dent_items.json 순서, 끝 미포함)
"""
import os, sys, json
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import *  # noqa: F401,F403,E402

a, b = int(sys.argv[1]), int(sys.argv[2])
items = json.load(open(os.path.join(DATA, "labels", "dent_items.json"), encoding="utf-8"))
OUT = os.path.join(FIGURES, "label_sheets"); os.makedirs(OUT, exist_ok=True)
T = 420


def tile(n, it):
    img = cv2.imdecode(np.fromfile(os.path.join(IMAGES[it["split"]], it["file"]), np.uint8), cv2.IMREAD_COLOR)
    m = np.zeros(img.shape[:2], np.uint8)
    for p in it["seg"]:
        cv2.fillPoly(m, [np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (0, 0, 255), 1)
    x, y, w, h = [int(round(v)) for v in it["bbox"]]
    mg = int(0.3 * max(w, h)) + 15
    v = img[max(0, y - mg):y + h + mg, max(0, x - mg):x + w + mg]
    s = T / max(v.shape[:2]); v = cv2.resize(v, (int(v.shape[1] * s), int(v.shape[0] * s)),
                                             interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    t = np.full((T, T, 3), 30, np.uint8); t[:v.shape[0], :v.shape[1]] = v
    cv2.rectangle(t, (0, 0), (58, 26), (0, 0, 0), -1)
    cv2.putText(t, str(n), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return t


for s0 in range(a, b, 12):
    ts = [tile(n, items[n]) for n in range(s0, min(s0 + 12, b))]
    while len(ts) < 12:
        ts.append(np.full((T, T, 3), 30, np.uint8))
    g = np.vstack([np.hstack(ts[r * 4:(r + 1) * 4]) for r in range(3)])
    cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(OUT, "sheet_%04d.jpg" % s0))
print("저장:", OUT, "(%d~%d)" % (a, b - 1))
