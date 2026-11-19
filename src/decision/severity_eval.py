# -*- coding: utf-8 -*-
"""6단계 — 손상 정도 산출 · 판정 후처리 설계 평가 (사전 등록: docs/analysis/손상정도_판정설계_사전등록.txt).

출력 (사진 단위)
  등급      손상 면적 비율(겹침은 한 번만) → 경미 / 중간 / 심각. 경계 근처면 '중간~심각' 같은 범위.
  수리 방식  유형별 규칙 (crack > dent > scratch > 나머지, evalkit.REPAIR). 판정을 정한 유형의 신뢰도가 낮으면 '검토 필요'.
지표
  틀린 확정 %   전체 사진 중 확정으로 냈는데 정답과 다른 비율  (주 지표)
  표시 %       범위 · 검토 필요로 낸 비율                   (조건 <= 30%)
  범위 적중 %   범위로 낸 것 중 정답 등급이 범위 안에 든 비율
D3 점수 검증 (공동 연구자 D3-A 재구성: 0.7 면적 백분위 + 0.3 개수 점수, 정규화 세부는 근사)
  정답 마스크 점수 vs 예측 마스크 점수의 순위 상관 · 평균 오차 · 3구간 일치율 — 면적 항 / 개수 항 / 합성 각각
사용: python src/decision/severity_eval.py   (val 에서 고르고 test 1회)
"""
import json, os, sys, itertools
import numpy as np
from pycocotools import mask as mu
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402

N_BOOT = 500
MAX_FLAG = 30.0


def ratio(rles, WH):
    return float(mu.area(mu.merge(rles))) / WH * 100 if rles else 0.0


def decisive(kinds):
    """수리 방식을 정하는 유형 (crack > dent > scratch > 나머지 알파벳순)."""
    if not kinds:
        return None
    return next((c for c in ek.PRIORITY if c in kinds), sorted(kinds)[0])


# ── D3-A 재구성 기준 (train 정답)
tr = ek.GT("train")
TR_R, TR_C, TR_S = [], [], []
for fn in tr.files:
    im = tr.imgs[fn]; anns = tr.coco.loadAnns(tr.coco.getAnnIds(imgIds=[im["id"]]))
    if not anns:
        continue
    TR_R.append(ratio([tr.coco.annToRLE(a) for a in anns], im["width"] * im["height"]))
    TR_C.append(len(anns)); cc = {}
    for a in anns:
        cc[a["category_id"]] = cc.get(a["category_id"], 0) + 1
    TR_S.append(max(cc.values()))
TR_R = np.sort(TR_R); C95, S95 = np.percentile(TR_C, 95), np.percentile(TR_S, 95)


def d3(r, classes):
    if not classes:
        return 0.0, 0.0, 0.0
    ext = np.searchsorted(TR_R, r, side="right") / len(TR_R)
    cc = {}
    for c in classes:
        cc[c] = cc.get(c, 0) + 1
    m = 0.5 * min(1, np.log1p(len(classes)) / np.log1p(C95)) + 0.5 * min(1, np.log1p(max(cc.values())) / np.log1p(S95))
    return 0.7 * ext + 0.3 * m, ext, m


def load(split):
    gt = ek.GT(split)
    cache = json.load(open(os.path.join(CACHE, "cache_%s_ens_E2_m1b.json" % split)))
    _, res = ek.run_pipeline(cache, gt, tau=0.25, need_rle=True)
    by = {}
    for r in res:
        by.setdefault(r["image_id"], []).append(r)
    D = []
    for fn in gt.files:
        im = gt.imgs[fn]; WH = im["width"] * im["height"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        if not anns:
            continue
        g_cls = [gt.cats[a["category_id"]] for a in anns]
        P = [dict(cls=gt.cats[p["category_id"]], conf=p["score"], rle=p["segmentation"]) for p in by.get(im["id"], [])]
        D.append(dict(WH=WH, g_ratio=ratio([gt.coco.annToRLE(a) for a in anns], WH), g_cls=g_cls, P=P))
    return D


def decide(d, ta, b, tc):
    """한 사진의 판정. 반환: (등급 확정?, 등급 맞음?, 범위 적중?, 수리 확정?, 수리 맞음?)"""
    Pa = [p for p in d["P"] if p["conf"] >= ta]
    pr = ratio([p["rle"] for p in Pa], d["WH"])
    gg = ek.grade(d["g_ratio"])
    near = [G for G in (ek.G1, ek.G2) if b > 1 and G / b <= pr <= G * b]
    if near:   # 경계 근처 → 인접 두 등급을 범위로
        G = near[0]; lo = 0 if G == ek.G1 else 1
        g_conf, g_ok, g_hit = 0, 0, int(gg in (lo, lo + 1))
    else:
        g_conf, g_ok, g_hit = 1, int(ek.grade(pr) == gg), 0
    kinds = {p["cls"] for p in d["P"]}
    sev = decisive(kinds)
    g_rep = ek.REPAIR.get(decisive(set(d["g_cls"])), "-")
    if sev is None:
        r_conf, r_ok = 1, 0                                   # '손상 없음' 으로 확정 → 정답이 있으니 틀림
    else:
        top = max(p["conf"] for p in d["P"] if p["cls"] == sev)
        r_conf = int(top >= tc)
        r_ok = int(ek.REPAIR.get(sev, "-") == g_rep)
    return g_conf, g_ok, g_hit, r_conf, r_ok


def metrics(rows, idx=None):
    R = rows if idx is None else rows[idx]
    n = len(R)
    g_wrong = ((R[:, 0] == 1) & (R[:, 1] == 0)).sum() / n * 100
    g_flag = (R[:, 0] == 0).sum() / n * 100
    g_hit = R[R[:, 0] == 0, 2].mean() * 100 if (R[:, 0] == 0).any() else np.nan
    r_wrong = ((R[:, 3] == 1) & (R[:, 4] == 0)).sum() / n * 100
    r_flag = (R[:, 3] == 0).sum() / n * 100
    return np.array([g_wrong, g_flag, g_hit, r_wrong, r_flag])


def run(D, ta, b, tc):
    return np.array([decide(d, ta, b, tc) for d in D], float)


out = []
val = load("val")
BASE = (0.25, 1.0, 0.0)
rng = np.random.default_rng(0)
Bv = [rng.integers(0, len(val), len(val)) for _ in range(N_BOOT)]
base_v = run(val, *BASE); mb = metrics(base_v)
out.append("== val 탐색 (기준: 겹침 한 번만 · 범위 없음 · 검토 없음)")
out.append("기준  등급 틀린 확정 %.1f%% · 수리 틀린 확정 %.1f%%" % (mb[0], mb[3]))
best_g, best_r = None, None
grid = list(itertools.product((0.25, 0.35, 0.5), (1.0, 1.1, 1.2, 1.3), (0.0, 0.4, 0.5, 0.6)))
res = {}
for ta, b, tc in grid:
    m = metrics(run(val, ta, b, tc)); res[(ta, b, tc)] = m
    if m[1] <= MAX_FLAG and (best_g is None or m[0] < res[best_g][0]): best_g = (ta, b, tc)
    if m[4] <= MAX_FLAG and (best_r is None or m[3] < res[best_r][3]): best_r = (ta, b, tc)
out.append("%-18s %10s %8s %10s | %10s %8s" % ("τa · b · τc", "등급틀린확정", "범위%", "범위적중%", "수리틀린확정", "검토%"))
for k in sorted(res, key=lambda k: res[k][0])[:6] + sorted(res, key=lambda k: res[k][3])[:4]:
    m = res[k]
    out.append("%-18s %9.1f%% %7.1f%% %9.1f%% | %9.1f%% %7.1f%%" % (str(k), m[0], m[1], m[2], m[3], m[4]))
out.append("선택 (표시 <= %.0f%%)  등급: τa=%.2f b=%.1f  ·  수리: τc=%.1f" % (MAX_FLAG, best_g[0], best_g[1], best_r[2]))
CHOSEN = (best_g[0], best_g[1], best_r[2])

for split, D in (("val", val), ("test", load("test"))):
    base = run(D, *BASE); ch = run(D, *CHOSEN)
    B = [rng.integers(0, len(D), len(D)) for _ in range(N_BOOT)]
    m0, m1 = metrics(base), metrics(ch)
    dd = np.array([metrics(ch, i) - metrics(base, i) for i in B]); s2 = 2 * np.nanstd(dd, axis=0)
    out.append("")
    out.append("== %s  선택 규칙 %s (사진 %d)" % (split, str(CHOSEN), len(D)))
    out.append("  등급  틀린 확정 %.1f → %.1f%% (%+.1f, 2σ %.1f) · 범위 표시 %.1f%% · 범위 적중 %.1f%%" % (m0[0], m1[0], m1[0] - m0[0], s2[0], m1[1], m1[2]))
    out.append("  수리  틀린 확정 %.1f → %.1f%% (%+.1f, 2σ %.1f) · 검토 표시 %.1f%%" % (m0[3], m1[3], m1[3] - m0[3], s2[3], m1[4]))
    # D3 점수 안정성
    G3, P3 = [], []
    for d in D:
        G3.append(d3(d["g_ratio"], d["g_cls"]))
        Pa = d["P"]
        P3.append(d3(ratio([p["rle"] for p in Pa], d["WH"]), [p["cls"] for p in Pa]))
    G3, P3 = np.array(G3), np.array(P3)
    out.append("  D3 점수 안정성 (정답 마스크 점수 vs 예측 마스크 점수)")
    for k, nm in ((0, "합성 (0.7 면적 + 0.3 개수)"), (1, "면적 백분위 항만"), (2, "개수 점수 항만")):
        rho = spearmanr(G3[:, k], P3[:, k]).correlation
        tert = np.percentile(G3[:, k], [33.3, 66.7])
        agree = (np.digitize(G3[:, k], tert) == np.digitize(P3[:, k], tert)).mean() * 100
        out.append("    %-28s 순위상관 %.3f · 평균오차 %.3f · 3구간 일치 %.1f%%" % (nm, rho, np.abs(G3[:, k] - P3[:, k]).mean(), agree))
txt = "\n".join(out); print(txt)
open(os.path.join(RESULTS_EXP, "severity_eval.txt"), "w", encoding="utf-8").write(txt)
