# -*- coding: utf-8 -*-
"""SAM 경계 보정 — 문제 B 중 '경계 부정확'을 겨냥 (학습 없음).

사용
    python src/experiments/sam_refine.py <split> <가중치 이름> <SAM 가중치>
    예) python src/experiments/sam_refine.py val cardd_v8s_640_s42 sam2.1_t.pt

YOLO 예측(신뢰도 0.25 이상, dent·scratch·crack)의 박스를 SAM 에 주고 마스크만 SAM 것으로 바꾼다.
유형·신뢰도는 YOLO 것을 그대로 둔다. 결과는 같은 형식의 캐시로 저장해 기존 평가 도구를 그대로 쓴다.
    저장: data/cache/cache_<split>_640_<가중치>_<SAM이름>.json

[실행 전에 정한 것]
  비교        같은 캐시에서 마스크만 바뀐 것 — Baseline vs SAM 보정
  목표 지표   mAP (마스크 경계 품질에 민감) · 3종 마스크 정탐률 (hard3_failure.py)
  제약        미탐률이 유의하게 늘면 탈락 (짝지은 부트스트랩 2σ)
  선택은 검증셋에서만. 통과하면 테스트셋 1회.
  시험(12장, 예측 18개)에서는 SAM 쪽 IoU 중앙값이 더 낮았다 (0.621 -> 0.597). 표본이 작아 전체로 잰다.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT, TAG, SAMW = sys.argv[1], sys.argv[2], sys.argv[3]
HARD = {"dent", "scratch", "crack"}
TAU = 0.25
from ultralytics import SAM  # noqa: E402
os.chdir(MODELS)
m = SAM(SAMW)
src = json.load(open(os.path.join(CACHE, "cache_%s_640_%s.json" % (SPLIT, TAG))))
out, t0, n_ch = {}, time.time(), 0
files = sorted(src)
for k, f in enumerate(files):
    items = [list(p) for p in src[f]]
    idx = [i for i, p in enumerate(items) if p[1] >= TAU and p[0] in HARD and len(p[3]) >= 6]
    if idx:
        r = m.predict(os.path.join(IMAGES[SPLIT], f), bboxes=[items[i][2] for i in idx],
                      verbose=False, device="cpu")[0]
        polys = r.masks.xy if r.masks is not None else []
        for i, pg in zip(idx, polys):
            pg = np.asarray(pg)
            if len(pg) >= 3:
                items[i][3] = [round(float(v), 1) for v in pg.reshape(-1)]; n_ch += 1
    out[f] = items
    if (k + 1) % 50 == 0:
        el = time.time() - t0
        print("  %d/%d (%.0f초, 남은 %.0f분)" % (k + 1, len(files), el, el / (k + 1) * (len(files) - k - 1) / 60)); sys.stdout.flush()
name = os.path.splitext(os.path.basename(SAMW))[0].replace(".", "")
p = os.path.join(CACHE, "cache_%s_640_%s_%s.json" % (SPLIT, TAG, name))
json.dump(out, open(p, "w"), separators=(",", ":"))
print("마스크 교체 %d건 · %.0f분 -> %s" % (n_ch, (time.time() - t0) / 60, p))
