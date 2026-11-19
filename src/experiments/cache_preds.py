# -*- coding: utf-8 -*-
"""예측을 한 번만 뽑아 저장한다.

낮은 신뢰도(0.01)까지 모두 저장해 두면 신뢰도 임계값·병합·팽창 같은
후처리 실험을 추론 없이 저장본 위에서 반복할 수 있다.
mAP 계산에도 낮은 신뢰도 예측이 필요하다.

사용: python cache_preds.py <split> <imgsz> [<imgsz> ...] [--weights <models/ 안 파일 이름>] [--limit N]
저장: cache_<split>_<imgsz>.json              (--weights 없음: 제3자 yolov8s, 예비 분석용)
      cache_<split>_<imgsz>_<가중치 이름>.json   (--weights cardd_v8s_640_s42 -> models/cardd_v8s_640_s42.pt)
      { 파일명: [[클래스, 신뢰도, [x1,y1,x2,y2], [x,y,x,y,...]], ...] }
"""
import json, os, sys, time
from ultralytics import YOLO

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
args = sys.argv[1:]
WNAME = LIMIT = None
if "--weights" in args:
    k = args.index("--weights"); WNAME = args[k + 1].replace(".pt", ""); del args[k:k + 2]
RETINA = "--retina" in args
if RETINA: args.remove("--retina")
if "--limit" in args:
    k = args.index("--limit"); LIMIT = int(args[k + 1]); del args[k:k + 2]
split = args[0]
sizes = [int(s) for s in args[1:]]
IMG = IMAGES[split]
files = sorted(f for f in os.listdir(IMG) if f.lower().endswith(".jpg"))[:LIMIT]
m = YOLO(os.path.join(MODELS, WNAME + ".pt") if WNAME else WEIGHTS["yolov8s"])
TAG = "_" + WNAME if WNAME else ""
names = {i: n.replace("_", " ").strip().lower() for i, n in m.names.items()}

for sz in sizes:
    out, t0 = {}, time.time()
    for i in range(0, len(files), 16):
        chunk = files[i:i+16]
        res = m.predict([os.path.join(IMG, f) for f in chunk], imgsz=sz, conf=0.01,
                        iou=0.7, max_det=100, verbose=False, device="cpu", retina_masks=RETINA)
        for f, r in zip(chunk, res):
            items = []
            if r.boxes is not None and len(r.boxes):
                xy = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int)
                cf = r.boxes.conf.cpu().numpy()
                polys = r.masks.xy if r.masks is not None else [None] * len(xy)
                for k in range(len(xy)):
                    pg = polys[k]
                    flat = [round(float(v), 1) for v in pg.reshape(-1)] if pg is not None and len(pg) >= 3 else []
                    items.append([names[cl[k]], round(float(cf[k]), 4),
                                  [round(float(v), 1) for v in xy[k]], flat])
            out[f] = items
        sys.stdout.write("\r  %s imgsz=%d  %d/%d (%.0f초)" % (split, sz, min(i+16, len(files)),
                                                           len(files), time.time()-t0))
        sys.stdout.flush()
    p = os.path.join(CACHE, "cache_%s_%d%s.json" % (split, sz, TAG))
    if LIMIT:
        p = p.replace(".json", "_limit%d.json" % LIMIT)
    if RETINA:
        p = p.replace(".json", "_retina.json")
    json.dump(out, open(p, "w"), separators=(",", ":"))
    n = sum(len(v) for v in out.values())
    print("\n  저장 %s · 예측 %d건 · 장당 %.1f건 · %.0f초 (장당 %.2f초)"
          % (os.path.basename(p), n, n/len(files), time.time()-t0, (time.time()-t0)/len(files)))
