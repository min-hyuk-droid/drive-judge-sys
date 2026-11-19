# -*- coding: utf-8 -*-
"""크기 구간별 박스 AP 와 마스크 AP 비교 (작은 손상에서 '찾기' 와 '마스크 그리기' 중 무엇이 병목인지).

박스는 예측 마스크에서 만든 박스다. 박스 AP 와 마스크 AP 의 차이가 크면 자리는 맞게 찾지만 모양을 못 그린다는 뜻.
신뢰도 필터 없이 전 예측 (COCO 방식).

사용
    python src/analysis/box_mask_gap.py <split> <캐시 이름> [<캐시 이름> ...]
"""
import json, os, sys, contextlib, io
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evalkit as ek
from paths import *  # noqa: F401,F403

AREAS = [("전체", 0, 1e10), ("<32²", 0, 32 ** 2), ("32²~64²", 32 ** 2, 64 ** 2),
         ("64²~128²", 64 ** 2, 128 ** 2), (">=128²", 128 ** 2, 1e10)]


def ap_by_area(gt, dets, typ):
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt.coco, gt.coco.loadRes(dets), typ)
        E.params.areaRng = [[lo, hi] for _, lo, hi in AREAS]
        E.params.areaRngLbl = [a[0] for a in AREAS]
        E.evaluate(); E.accumulate()
    pr = E.eval["precision"]
    ap, ap50 = [], []
    for a in range(len(AREAS)):
        p = pr[:, :, :, a, -1]; p = p[p > -1]; ap.append(p.mean() * 100)
        q = pr[0, :, :, a, -1]; q = q[q > -1]; ap50.append(q.mean() * 100)
    return ap, ap50


if __name__ == "__main__":
    split, names = sys.argv[1], sys.argv[2:]
    gt = ek.GT(split)
    fid = {fn: gt.imgs[fn]["id"] for fn in gt.files}
    L = ["%s · 크기 구간별 박스/마스크 AP (전 예측)" % split, ""]
    for name in names:
        cache = json.load(open(os.path.join(CACHE, name + ".json")))
        out, res = ek.run_pipeline(cache, gt, tau=0.0)
        bb = [dict(image_id=fid[fn], category_id=gt.cat_id[r["cls"]], score=r["conf"],
                   bbox=[r["box"][0], r["box"][1], r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]])
              for fn in gt.files for r in out[fn]]
        m, m50 = ap_by_area(gt, res, "segm")
        b, b50 = ap_by_area(gt, bb, "bbox")
        L.append(name)
        L.append("%-12s" % "" + "".join("%11s" % a[0] for a in AREAS))
        for lbl, v in (("박스 AP50", b50), ("마스크 AP50", m50), ("박스 AP", b), ("마스크 AP", m),
                       ("박스-마스크", [x - y for x, y in zip(b, m)])):
            L.append("%-12s" % lbl + "".join("%11.1f" % x for x in v))
        L.append("")
    txt = "\n".join(L); print(txt)
    open(os.path.join(RESULTS_EXP, "box_mask_gap_%s.txt" % split), "w", encoding="utf-8").write(txt)
