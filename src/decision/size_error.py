# -*- coding: utf-8 -*-
"""크기 축(cm) 의 측정 오차 — 축척을 몰라도 잴 수 있는 부분만 잰다.
사전 등록: docs/analysis/등급체계_크기깊이_사전등록.txt

왜   실무 기준은 덴트 '직경' · 스크래치 '길이' (cm). 축척(mm/화소)이 정확하다고 해도
     검출 마스크의 길이 오차는 그대로 cm 오차가 된다 (상대오차는 축척과 무관).
     → 이 오차 분포로 '경계 근처 범위 표시' 의 폭을 정한다.
측정 정답 손상(dent · scratch) 마다 같은 유형 예측(E2+M1-b, 신뢰도 0.35)과 마스크 IoU 최대인 것을 짝지음 (IoU ≥ 0.3).
     길이 = 최대 캘리퍼 길이(볼록 껍질 위 가장 먼 두 점), 덴트는 등가 직경 √(4A/π) 도 함께.
     상대오차 = 예측 길이 / 정답 길이. 폭 b = |log 비| 의 90% · 95% 분위 → e^q − 1.
     val 에서 폭을 정하고 test 에서 그 폭을 넘는 비율(= 틀린 확정의 상한)을 확인.
"""
import os, sys, json
import numpy as np, cv2
from pycocotools import mask as mu
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402

TAU, MIN_IOU = 0.35, 0.3


def feret(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    h = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float64)
    d = np.sqrt(((h[:, None] - h[None]) ** 2).sum(-1))
    return float(d.max())


def eqd(m):
    return float(np.sqrt(4 * m.sum() / np.pi))


def collect(split):
    gt = ek.GT(split)
    cache = json.load(open(os.path.join(CACHE, "cache_%s_ens_E2_m1b.json" % split)))
    _, res = ek.run_pipeline(cache, gt, tau=TAU, need_rle=True)
    by = {}
    for r in res:
        by.setdefault(r["image_id"], []).append(r)
    rows, n_gt = [], {"dent": 0, "scratch": 0}
    for fn in gt.files:
        im = gt.imgs[fn]
        anns = [a for a in gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]])) if gt.cats[a["category_id"]] in n_gt]
        for a in anns:
            c = gt.cats[a["category_id"]]; n_gt[c] += 1
            ps = [p for p in by.get(im["id"], []) if gt.cats[p["category_id"]] == c]
            if not ps:
                continue
            g = gt.coco.annToRLE(a)
            ious = mu.iou([p["segmentation"] for p in ps], [g], [0])[:, 0]
            k = int(np.argmax(ious))
            if ious[k] < MIN_IOU:
                continue
            gm = mu.decode(g).astype(bool); pm = mu.decode(ps[k]["segmentation"]).astype(bool)
            rows.append(dict(cls=c, iou=float(ious[k]), feret=feret(pm) / feret(gm), eqd=eqd(pm) / eqd(gm),
                             area=pm.sum() / gm.sum(), gl=feret(gm)))
    return rows, n_gt


def q_band(r, q):
    return float(np.exp(np.percentile(np.abs(np.log(r)), q)) - 1)


L, bands = [], {}
for split in ("val", "test"):
    rows, n_gt = collect(split)
    L.append("== %s" % split)
    for c, meas in (("dent", ("feret", "eqd", "area")), ("scratch", ("feret", "area"))):
        rs = [r for r in rows if r["cls"] == c]
        L.append("  %s  정답 %d · 짝지어짐 %d (%.1f%%)" % (c, n_gt[c], len(rs), len(rs) / n_gt[c] * 100))
        for m in meas:
            v = np.array([r[m] for r in rs])
            bs = np.random.default_rng(0)
            med = [np.median(np.abs(bs.choice(v, len(v)) - 1)) for _ in range(300)]
            line = "    %-6s 상대오차 중앙값 %5.1f%% [%.1f~%.1f] · 과소(<1) %4.1f%% · 폭90 %5.1f%% · 폭95 %5.1f%%" % (
                m, np.median(np.abs(v - 1)) * 100, *np.percentile(med, [2.5, 97.5]) * 100,
                (v < 1).mean() * 100, q_band(v, 90) * 100, q_band(v, 95) * 100)
            if split == "val":
                bands[(c, m)] = (q_band(v, 90), q_band(v, 95))
            else:
                b90, b95 = bands[(c, m)]
                out90 = (np.abs(np.log(v)) > np.log(1 + b90)).mean() * 100
                out95 = (np.abs(np.log(v)) > np.log(1 + b95)).mean() * 100
                line += "  | val 폭 적용: 폭90 밖 %.1f%% · 폭95 밖 %.1f%%" % (out90, out95)
            L.append(line)
txt = "\n".join(L); print(txt)
open(os.path.join(RESULTS_EXP, "size_error.txt"), "w", encoding="utf-8").write(txt)
