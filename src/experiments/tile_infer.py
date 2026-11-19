# -*- coding: utf-8 -*-
"""사진 조각 추론 — 문제 A (작은 손상) 겨냥, 학습 없음.

사용
    python src/experiments/tile_infer.py <split> <가중치 이름> [격자 n=2] [겹침 0.2]
    예) python src/experiments/tile_infer.py val cardd_v8s_640_s42

사진 전체를 640 으로 한 번 보고, 사진을 n×n 조각(겹침 20%)으로 잘라 각 조각을 다시 640 으로 본다.
조각 안에서는 손상이 약 n 배 크게 보인다. 두 결과를 합친 뒤 같은 유형끼리
박스 IoU 0.5 이상 또는 작은 쪽 기준 겹침 0.7 이상이면 신뢰도 높은 것만 남긴다 (조각 경계 중복 제거).
저장 형식은 cache_preds.py 와 같다 -> data/cache/cache_<split>_tile<n>_<가중치>.json

[실행 전에 정한 것]
  비교   R0-a 전체 추론(cache_<split>_640_<가중치>) vs 조각 추론
  판정   judge_train.py 와 같은 기준 (학습 노이즈 R0-b 와 부트스트랩 2σ 를 모두 넘어야 개선)
  주 지표 작은 손상 정탐률 · crack 정탐률 · AP dent/scratch/crack
  선택은 검증셋에서만. 통과하면 테스트셋 1회.
R1(1024 재학습)은 학습 크기를 바꿨고, 이것은 학습은 그대로 두고 추론 때만 확대한다.

[v1 -> v2 수정, 2026-09-29 · 검증셋 결과를 보고 바꿈, 테스트셋은 v1·v2 모두 보지 않음]
  v1 (모드 all)  : 조각 예측을 전부 합침. 작은 손상 정탐률 +4.3%p 였으나 mAP 53.2 -> 17.9,
                  glass AP 93 -> 2.7. 조각 안의 '부분' 예측이 신뢰도가 높으면 전체 사진의 큰 예측을
                  작은 쪽 기준 겹침(=1)으로 지워버렸다.
  v2 (모드 small): 조각 예측 중 원본 기준 박스 넓이 < 128² 이고 조각 안쪽 경계에 닿지 않는 것만 추가.
                  전체 사진 예측은 모두 유지하고, 조각 예측이 전체 예측과 겹치면(작은 쪽 기준 0.5 이상) 버린다.
  v2 결과는 비교 조건 오류였다: 마지막 중복 제거가 전체 사진 예측끼리에도 적용되어
                  '억제 후처리'(exp_b, 이미 탈락)가 섞였다 (중복 0.23 -> 0.08, 미탐 +2.4%p 로 exp_b 와 같은 모양).
  v3 (모드 small, 이 버전): 전체 사진 예측은 손대지 않는다. 조각에서 온 작은 예측끼리만 중복을 제거해 더한다.
                  조각 원본 예측도 따로 저장한다 (data/cache/tileraw_<split>_tile<n>_<가중치>.json).
"""
import json, os, sys, time
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT, W_NAME = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 2
OV = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
MODE = sys.argv[5] if len(sys.argv) > 5 else "small"
S_TH = 128 ** 2
m = YOLO(os.path.join(MODELS, W_NAME + ".pt"))
names = {i: n.replace("_", " ").strip().lower() for i, n in m.names.items()}
IMG = IMAGES[SPLIT]
files = sorted(f for f in os.listdir(IMG) if f.lower().endswith(".jpg"))
import cv2  # noqa: E402


def read(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def preds(img, ox=0, oy=0):
    r = m.predict(img, imgsz=640, conf=0.01, iou=0.7, max_det=100, verbose=False, device="cpu")[0]
    out = []
    if r.boxes is None or not len(r.boxes): return out
    xy = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
    polys = r.masks.xy if r.masks is not None else [None] * len(xy)
    for k in range(len(xy)):
        pg = polys[k]
        if pg is None or len(pg) < 3: continue
        pg = np.asarray(pg) + [ox, oy]
        b = xy[k] + [ox, oy, ox, oy]
        out.append([names[cl[k]], round(float(cf[k]), 4), [round(float(v), 1) for v in b],
                    [round(float(v), 1) for v in pg.reshape(-1)]])
    return out


def iou_ios(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return it / max(1e-9, aa + bb - it), it / max(1e-9, min(aa, bb))


out, raw, t0 = {}, {}, time.time()
for k, f in enumerate(files):
    img = read(os.path.join(IMG, f)); H, W = img.shape[:2]
    P = preds(img)
    T = []
    tw, th = int(W / (N - (N - 1) * OV)), int(H / (N - (N - 1) * OV))
    xs = np.linspace(0, W - tw, N).astype(int); ys = np.linspace(0, H - th, N).astype(int)
    for y0 in ys:
        for x0 in xs:
            for q in preds(img[y0:y0 + th, x0:x0 + tw], x0, y0):
                q.append((x0, y0))
                T.append(q)
    if MODE == "all":
        P = P + [q[:4] for q in T]
    else:
        add = []
        for q in T:
            b = q[2]; x0, y0 = q[4]
            if (b[2] - b[0]) * (b[3] - b[1]) >= S_TH: continue
            e = 2  # 조각 안쪽 경계에 닿으면 잘린 예측일 수 있음 (사진 바깥 경계는 괜찮음)
            if (x0 > 0 and b[0] <= x0 + e) or (y0 > 0 and b[1] <= y0 + e) or                (x0 + tw < W and b[2] >= x0 + tw - e) or (y0 + th < H and b[3] >= y0 + th - e):
                continue
            if any(p[0] == q[0] and iou_ios(p[2], b)[1] >= 0.5 for p in P): continue
            add.append(q[:4])
        kept_add = []
        for q in sorted(add, key=lambda z: -z[1]):       # 조각 예측끼리만 중복 제거 (겹침 영역)
            if any(r[0] == q[0] and max(iou_ios(q[2], r[2])[0] >= 0.5, iou_ios(q[2], r[2])[1] >= 0.7) for r in kept_add):
                continue
            kept_add.append(q)
        P = P + kept_add
    raw[f] = [q[:4] + [list(map(int, q[4]))] for q in T]
    keep = sorted(P, key=lambda z: -z[1])
    out[f] = keep
    if (k + 1) % 100 == 0:
        el = time.time() - t0
        print("  %d/%d (%.0f초, 남은 %.0f분)" % (k + 1, len(files), el, el / (k + 1) * (len(files) - k - 1) / 60)); sys.stdout.flush()
p = os.path.join(CACHE, "cache_%s_tile%d%s_%s.json" % (SPLIT, N, "" if MODE == "all" else MODE, W_NAME))
json.dump(out, open(p, "w"), separators=(",", ":"))
json.dump(raw, open(os.path.join(CACHE, "tileraw_%s_tile%d_%s.json" % (SPLIT, N, W_NAME)), "w"), separators=(",", ":"))
print("저장 %s · 예측 %d건 · %.0f분" % (os.path.basename(p), sum(len(v) for v in out.values()), (time.time() - t0) / 60))
