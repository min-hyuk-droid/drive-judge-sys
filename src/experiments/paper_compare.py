# -*- coding: utf-8 -*-
"""논문 표 IV·V 와 같은 방식으로 test 374장 COCO 지표를 잰다 (신뢰도 필터 없이 전 예측).

사용
    python src/experiments/paper_compare.py <캐시 이름> [<캐시 이름> ...]
    예) python src/experiments/paper_compare.py cache_test_640_cardd_v8s_640_s42 cache_test_ens_E2

지표: segm AP, AP50, AP75, APS/APM/APL (COCO 크기 구간 32²·96²), 클래스별 AP, 그리고 bbox AP.
bbox 는 마스크에서 만든 박스라 논문의 박스 헤드 결과와 엄밀히 같지는 않다.
"""
import json, os, sys, contextlib, io
import numpy as np
from pycocotools.cocoeval import COCOeval
import evalkit as ek

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

ARGS = sys.argv[1:]
SPLIT = "test"
if ARGS and ARGS[0].startswith("--split="):
    SPLIT = ARGS.pop(0).split("=", 1)[1]
gt = ek.GT(SPLIT)
rows = {}
for name in ARGS:
    cache = json.load(open(os.path.join(CACHE, name + ".json")))
    out, res = ek.run_pipeline(cache, gt, tau=0.0)          # 전 예측
    fid = {fn: gt.imgs[fn]["id"] for fn in gt.files}
    bb = [dict(image_id=fid[fn], category_id=gt.cat_id[r["cls"]], score=r["conf"],
               bbox=[r["box"][0], r["box"][1], r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]])
          for fn in gt.files for r in out[fn]]
    R = {}
    for typ, dets in (("segm", res), ("bbox", bb)):
        with contextlib.redirect_stdout(io.StringIO()):
            E = COCOeval(gt.coco, gt.coco.loadRes(dets), typ); E.evaluate(); E.accumulate(); E.summarize()
        s = E.stats * 100
        R[typ] = dict(AP=s[0], AP50=s[1], AP75=s[2], APS=s[3], APM=s[4], APL=s[5])
        prec = E.eval["precision"]
        for k, cid in enumerate(E.params.catIds):
            p = prec[:, :, k, 0, -1]; p = p[p > -1]
            R[typ][gt.cats[cid]] = float(p.mean() * 100)
    rows[name] = R

keys = ["AP", "AP50", "AP75", "APS", "APM", "APL", "dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
L = ["%s · COCO 지표 (신뢰도 필터 없음) · mask / box" % SPLIT, ""]
L.append("%-14s" % "" + "".join("%26s" % n[-24:] for n in rows))
for k in keys:
    L.append("%-14s" % k + "".join("%26s" % ("%.1f / %.1f" % (rows[n]["segm"][k], rows[n]["bbox"][k])) for n in rows))
print("\n".join(L))
open(os.path.join(RESULTS_EXP, "paper_compare_%s.txt" % SPLIT), "w", encoding="utf-8").write("\n".join(L))
json.dump(rows, open(os.path.join(RESULTS_EXP, "paper_compare_%s.json" % SPLIT), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
