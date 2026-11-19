# -*- coding: utf-8 -*-
"""면적 0.70배 결과가 실제 현상인지, 면적 환산 방식의 오류인지 가린다.

세 방식으로 같은 예측 마스크의 넓이를 잰다.
  A (지난 분석)  추론 해상도 마스크 화소 수 x (원본넓이 / 추론마스크넓이)
  B (이번 분석)  원본 좌표 다각형(masks.xy)을 원본 크기로 채워 센 화소 수
  C (기준)       retina_masks=True 로 원본 해상도에서 직접 만든 마스크 화소 수
C 가 가장 믿을 만한 기준이다. A/C 가 약 0.67 이면 지난 결과는 여백 계산 오류다.
"""
import os, json
import numpy as np, cv2
from ultralytics import YOLO

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
IMG = IMAGES["test"]
files = ["000905.jpg", "000042.jpg", "000550.jpg", "002707.jpg", "000090.jpg",
         "000033.jpg", "000191.jpg", "001799.jpg"]           # 가로·세로 섞인 묶음
m = YOLO(WEIGHTS["yolov8s"])
paths = [os.path.join(IMG, f) for f in files]

ra = m.predict(paths, imgsz=1024, conf=0.25, verbose=False, device="cpu")                    # A, B
rc = m.predict(paths, imgsz=1024, conf=0.25, verbose=False, device="cpu", retina_masks=True)  # C

print("%-12s %9s %14s %8s %8s %8s" % ("파일", "원본", "추론마스크", "A/C", "B/C", "검출수"))
AC, BC = [], []
for f, a, c in zip(files, ra, rc):
    H, W = a.orig_shape
    if a.masks is None or c.masks is None:
        print("%-12s 검출 없음" % f); continue
    md = a.masks.data.cpu().numpy(); mh, mw = md.shape[1:]
    cd = c.masks.data.cpu().numpy()
    n = min(len(md), len(cd))
    for k in range(n):
        A = md[k].sum() * (W * H) / float(mh * mw)
        mk = np.zeros((H, W), np.uint8)
        pg = a.masks.xy[k]
        if len(pg) >= 3:
            cv2.fillPoly(mk, [pg.round().astype(np.int32)], 1)
        Bv = mk.sum(); Cv = cd[k].sum()
        if Cv > 0:
            AC.append(A / Cv); BC.append(Bv / Cv)
    print("%-12s %4dx%-4d %6dx%-6d %8.3f %8.3f %8d" % (f, W, H, mw, mh,
          np.median(AC[-n:]) if n else 0, np.median(BC[-n:]) if n else 0, n))
print()
print("전체 마스크 %d개" % len(AC))
print("  A/C (지난 분석 방식)  중앙값 %.3f   <- 1.0 이 아니면 지난 방식에 오류" % np.median(AC))
print("  B/C (이번 분석 방식)  중앙값 %.3f   <- 1.0 에 가까워야 정상" % np.median(BC))
