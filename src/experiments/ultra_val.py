# -*- coding: utf-8 -*-
"""공동 연구자 기준 전체 성능 — Ultralytics model.val() 의 Mask mAP50-95 (val 810장).

공동 연구자 기록의 'Val Mask mAP50-95' (R0 56.85 · R0-b 55.21) 와 같은 방식으로 잰다.
사용: python src/experiments/ultra_val.py <가중치 이름> [<가중치 이름> ...] [--imgsz 1024]
결과: results/experiments/ultra_val.json 에 이름별로 누적
"""
import json, os, sys
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

args = sys.argv[1:]
IMGSZ = 640
if "--imgsz" in args:
    k = args.index("--imgsz"); IMGSZ = int(args[k + 1]); del args[k:k + 2]
OUT = os.path.join(RESULTS_EXP, "ultra_val.json")
res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
for name in args:
    if "p2" in name:   # P2-seg 는 마스크 해상도가 달라 검증기 패치 필요 (p2_seg.py)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import p2_seg; p2_seg.patch_validator()
    m = YOLO(os.path.join(MODELS, name + ".pt"))
    r = m.val(data=os.path.join(YOLO_ROOT, "dataset.yaml"), split="val", imgsz=IMGSZ, batch=16,
              device="cpu", plots=False, verbose=False, project=os.path.join(RESULTS_EXP, "ultra_val_runs"), name=name, exist_ok=True)
    res[name] = dict(imgsz=IMGSZ, mask_map=round(r.seg.map * 100, 2), mask_map50=round(r.seg.map50 * 100, 2),
                     box_map=round(r.box.map * 100, 2))
    print(name, res[name], flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
