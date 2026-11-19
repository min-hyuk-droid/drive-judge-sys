# -*- coding: utf-8 -*-
"""유형별 등급 기준 분석 — 공통 기준(사진 면적 3등분) vs 유형별 기준(유형별 3등분).

단위: 사진 안 같은 유형 손상의 합집합 면적 비율 (%).  기준값은 train 정답 분포의 33 · 67 백분위.
비교 1) 유형별 크기 분포 · 공통 기준으로 나눴을 때 유형별 등급 쏠림
비교 2) 안정성: 정답 마스크 등급 vs 예측 마스크 등급 (E2+M1-b, 신뢰도 0.35, 범위 표시 ±20%) — 틀린 확정 · 범위 표시
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa
from paths import *  # noqa

def per_type(gt, split_preds=None):
    rows = []   # (유형, 정답 비율, 예측 비율 or None)
    by = {}
    if split_preds is not None:
        for r in split_preds: by.setdefault(r["image_id"], []).append(r)
    for fn in gt.files:
        im = gt.imgs[fn]; WH = im["width"] * im["height"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        if not anns: continue
        G = {}
        for a in anns: G.setdefault(gt.cats[a["category_id"]], []).append(gt.coco.annToRLE(a))
        P = {}
        for p in by.get(im["id"], []):
            if p["score"] >= 0.35: P.setdefault(gt.cats[p["category_id"]], []).append(p["segmentation"])
        for c in set(G) | (set(P) if split_preds is not None else set()):
            g = float(mu.area(mu.merge(G[c]))) / WH * 100 if c in G else 0.0
            p = float(mu.area(mu.merge(P[c]))) / WH * 100 if c in P else 0.0
            rows.append((c, g, p))
    return rows

tr = ek.GT("train"); TR = per_type(tr)
types = sorted({r[0] for r in TR})
allv = np.array([r[1] for r in TR])
GLOBAL = (ek.G1, ek.G2)
TYPE_TH = {c: tuple(np.percentile([r[1] for r in TR if r[0] == c], [33.3, 66.7])) for c in types}
out = ["1. train 정답 — 유형별 면적 비율(%) 분포 (사진 안 같은 유형 합집합)",
       "%-14s %6s %8s %8s %8s | 공통 기준(%.1f/%.1f)으로 나눈 등급 비율 경미/중간/심각 | 유형별 기준값" % ("유형", "건수", "25%", "중앙값", "75%", *GLOBAL)]
for c in types:
    v = np.array([r[1] for r in TR if r[0] == c]); g = np.digitize(v, GLOBAL)
    out.append("%-14s %6d %8.1f %8.1f %8.1f |   %4.0f / %4.0f / %4.0f %%                         | %.1f / %.1f" %
               (c, len(v), *np.percentile(v, [25, 50, 75]), *(np.bincount(g, minlength=3) / len(v) * 100), *TYPE_TH[c]))

def grade(v, th): return 0 if v < th[0] else (2 if v > th[1] else 1)
def judge(rows, th_of, band=1.2):
    n = wrong = flag = hit = 0
    for c, g, p in rows:
        if g == 0: continue                      # 정답에 없는 유형(오탐)은 등급 대상 아님
        th = th_of(c); gg = grade(g, th); n += 1
        near = [t for t in th if t / band <= p <= t * band]
        if near:
            flag += 1; lo = 0 if near[0] == th[0] else 1; hit += gg in (lo, lo + 1)
        else:
            wrong += grade(p, th) != gg
    return wrong / n * 100, flag / n * 100, hit / max(1, flag) * 100, n

for split in ("val", "test"):
    gt = ek.GT(split)
    cache = json.load(open(os.path.join(CACHE, "cache_%s_ens_E2_m1b.json" % split)))
    _, res = ek.run_pipeline(cache, gt, tau=0.25, need_rle=True)
    rows = per_type(gt, res)
    out.append(""); out.append("2. %s — 유형 단위 등급 안정성 (정답 vs 예측, 범위 ±20%%)" % split)
    out.append("%-14s | %-28s | %-28s" % ("유형", "공통 기준: 틀린확정 · 범위표시", "유형별 기준: 틀린확정 · 범위표시"))
    for c in types:
        sub = [r for r in rows if r[0] == c]
        a = judge(sub, lambda _: GLOBAL); b = judge(sub, lambda c: TYPE_TH[c])
        out.append("%-14s | %6.1f%% · %5.1f%% (적중 %3.0f%%) | %6.1f%% · %5.1f%% (적중 %3.0f%%)  n=%d" % (c, a[0], a[1], a[2], b[0], b[1], b[2], a[3]))
    a = judge(rows, lambda _: GLOBAL); b = judge(rows, lambda c: TYPE_TH[c])
    out.append("%-14s | %6.1f%% · %5.1f%% (적중 %3.0f%%) | %6.1f%% · %5.1f%% (적중 %3.0f%%)  n=%d" % ("전체", a[0], a[1], a[2], b[0], b[1], b[2], a[3]))
txt = "\n".join(out); print(txt)
open(os.path.join(RESULTS_EXP, "type_grade.txt"), "w", encoding="utf-8").write(txt)
