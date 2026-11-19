# -*- coding: utf-8 -*-
"""부위 데이터 검증 3% (또는 검사 5%) 사진에 웹과 같은 검출기 + 부위 모델을 돌려 예측을 저장 (규칙 비교는 저장본으로)

검출기 = run_photo.py 와 같음 (S4+s4b 앙상블 + M1-b, 카드 찾기 없음). 신뢰도 0.05 이상 전부 저장 (TH_OUT 최솟값).
부위   = aihubpart_v8s_640_last, 신뢰도 0.05 이상 전부 저장.
사용  python -I src/analysis/part_pipeline_cache.py [--split val|test] [--part 가중치]
출력  data/cache/part_pipeline_<split>.json  {파일: {"det": [[cls, conf, poly]], "part": [[name, conf, poly]]}}
"""
import json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, MODELS, CACHE  # noqa: E402
import run_photo as rp  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SPLIT = "test" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test" else "val"
PW = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "aihubpart_v8s_640_last"
D = os.path.join(DATA, "aihub_part")
OUT = os.path.join(CACHE, "part_pipeline_%s%s.json" % (SPLIT, "" if PW == "aihubpart_v8s_640_last" else "_" + PW))

from ultralytics import YOLO  # noqa: E402
pm = YOLO(os.path.join(MODELS, PW + ".pt"))
cache = json.load(open(OUT)) if os.path.exists(OUT) else {}
files = sorted(os.listdir(os.path.join(D, "images", SPLIT)))
r4 = lambda a: [round(float(v), 1) for v in np.asarray(a).reshape(-1)]
for k, f in enumerate(files):
    if f in cache:
        continue
    img = rp.imread(os.path.join(D, "images", SPLIT, f))
    preds = rp.refine_small(img, rp.ensemble(rp.member_preds(img)))
    det = [[c, round(cf, 4), r4(pg)] for c, cf, _, pg in preds if cf >= 0.05 and len(pg) >= 6]
    r = pm.predict(img, imgsz=640, conf=0.05, verbose=False, device="cpu")[0]
    part = []
    if r.masks is not None:
        for c, cf, xy in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.masks.xy):
            if len(xy) >= 3:
                part.append([pm.names[c], round(float(cf), 4), r4(xy)])
    cache[f] = {"det": det, "part": part}
    if k % 200 == 0:
        print("  %d/%d" % (k, len(files)), flush=True)
        json.dump(cache, open(OUT, "w"))
json.dump(cache, open(OUT, "w"))
print("저장:", OUT, len(cache))
