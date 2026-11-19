# -*- coding: utf-8 -*-
"""뭉침 · 중복 진단 — 새 등급 체계(dent · scratch 최대 길이 cm)에서 범위 오차가 얼마나, 어떤 모양으로 생기나.

decide.py 는 유형마다 신뢰도 0.35 이상 예측 중 '가장 긴 것' 의 최대 길이로 크기를 정한다.
그래서 진단도 사진 · 유형 단위 최대 길이로 한다 (size_error.py 는 짝지어진 손상만 봤음 → 뭉침이 빠짐).

  정답 쪽  CarDD 규칙: 같은 부품의 같은 유형 인접 손상은 하나로, 부품 경계를 넘으면 나눔 (논문 III-B)
           → 정답 하나가 떨어진 조각 여러 개(연결 성분 >= 2)인 비율을 같이 셈
  예측 분류 (같은 유형만 비교, cov = 교집합 / 정답 면적, in = 교집합 / 예측 면적)
    뭉침    예측 하나가 정답 2개 이상을 각각 cov >= 0.3 으로 덮음
    짝      정답과 IoU >= 0.5
    과대    정답 하나와 겹치지만 IoU < 0.5 이고 예측이 정답보다 1.5배 넘게 큼
    과소 · 쪼개짐  정답 하나와 겹치지만 IoU < 0.5 이고 예측이 더 작음
    배경    같은 유형 정답과 거의 안 겹침 (in < 0.1)
  길이 오차  e = log(예측 최대 길이 / 정답 최대 길이), 폭 밖 = |e| > log(1.35) (decide.py LEN_BAND)
  가상 수정 (오라클)
    뭉침 해소   뭉침 예측을 그것이 덮은 정답들로 바꿈
    쪼개짐 해소 한 정답 안에 대부분 들어간(in >= 0.5) 예측이 2개 이상이면 그 정답 하나로 바꿈
    범위 전부   정답과 겹치는 모든 예측을 가장 많이 겹친 정답으로 바꿈 (범위 오차의 상한)
  노이즈  사진 단위 짝지은 부트스트랩 1000회 2σ
사용: python src/analysis/merge_dup_diag.py <split>
"""
import json, os, sys
import numpy as np
import cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "decision"))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402
from decide import length_px, TAU_AREA, LEN_BAND  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
CLS = ("dent", "scratch")
BAND = np.log(LEN_BAND)
N_BOOT = 1000

gt = ek.GT(SPLIT)
cache = json.load(open(os.path.join(CACHE, "cache_%s_ens_E2_m1b.json" % SPLIT)))
_, res = ek.run_pipeline(cache, gt, tau=0.25, need_rle=True)
by = {}
for r in res:
    if r["score"] >= TAU_AREA:
        by.setdefault(r["image_id"], []).append(r)


def ncomp(rle):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mu.decode(rle).astype(np.uint8))
    return int((st[1:, cv2.CC_STAT_AREA] >= 20).sum())


rows = []        # 사진 · 유형마다 하나
g_multi = g_tot = 0
kind_cnt = {}
for fn in gt.files:
    im = gt.imgs[fn]
    anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
    for c in CLS:
        G = [gt.coco.annToRLE(a) for a in anns if gt.cats[a["category_id"]] == c]
        P = [p["segmentation"] for p in by.get(im["id"], []) if gt.cats[p["category_id"]] == c]
        P = [dict(p, counts=p["counts"].encode()) if isinstance(p["counts"], str) else p for p in P]
        if not G and not P:
            continue
        for g in G:
            g_tot += 1; g_multi += ncomp(g) >= 2
        Lg = max((length_px(g) for g in G), default=0.0)
        if not G:
            rows.append(dict(kind="FP만", e=None)); continue
        if not P:
            rows.append(dict(kind="미탐", e=None)); continue
        nP, nG = len(P), len(G)
        iou = np.array(mu.iou(P, G, [0] * nG)).reshape(nP, nG)
        inn = np.array(mu.iou(P, G, [1] * nG)).reshape(nP, nG)              # 교집합 / 예측 면적
        cov = np.array(mu.iou(G, P, [1] * nP)).reshape(nG, nP).T            # 교집합 / 정답 면적
        pa = mu.area(P); ga = mu.area(G)
        kinds = []
        for i in range(nP):
            if (cov[i] >= 0.3).sum() >= 2: k = "뭉침"
            elif iou[i].max() >= 0.5: k = "짝"
            elif inn[i].max() < 0.1: k = "배경"
            else:
                j = int(np.argmax(inn[i])); k = "과대" if pa[i] > 1.5 * ga[j] else "과소·쪼개짐"
            kinds.append(k); kind_cnt[k] = kind_cnt.get(k, 0) + 1
        Lp_each = [length_px(p) for p in P]
        imax = int(np.argmax(Lp_each)); Lp = Lp_each[imax]
        Lg_each = [length_px(g) for g in G]

        def max_len(items):
            return max((x for x in items), default=0.0)

        # 오라클: 뭉침 해소
        o1 = []
        for i in range(nP):
            if kinds[i] == "뭉침": o1 += [Lg_each[j] for j in np.nonzero(cov[i] >= 0.3)[0]]
            else: o1.append(Lp_each[i])
        # 오라클: 쪼개짐 해소
        o2 = list(Lp_each)
        for j in range(nG):
            inside = np.nonzero(inn[:, j] >= 0.5)[0]
            if len(inside) >= 2:
                for i in inside: o2[i] = Lg_each[j]
        # 오라클: 범위 전부 (겹치면 가장 많이 겹친 정답으로)
        o3 = [Lg_each[int(np.argmax(inn[i]))] if inn[i].max() >= 0.1 else Lp_each[i] for i in range(nP)]
        f = lambda L: float(np.log(max(L, 1.0) / Lg))
        rows.append(dict(kind=kinds[imax], e=f(Lp), o1=f(max_len(o1)), o2=f(max_len(o2)), o3=f(max_len(o3))))

R = [r for r in rows if r["e"] is not None]
E = {k: np.array([r[k] for r in R]) for k in ("e", "o1", "o2", "o3")}
out_rate = lambda e: (np.abs(e) > BAND).mean() * 100
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(R), len(R)) for _ in range(N_BOOT)]

print("== %s · E2+M1-b · dent·scratch · 크기 계산 신뢰도 %.2f 이상" % (SPLIT, TAU_AREA))
print("사진·유형 단위 %d (정답·예측 둘 다 있음 %d · 미탐 %d · FP만 %d)" % (
    len(rows), len(R), sum(r["kind"] == "미탐" for r in rows), sum(r["kind"] == "FP만" for r in rows)))
print("정답 중 떨어진 조각 2개 이상 (같은 부품 인접 손상을 하나로 묶은 라벨): %d / %d = %.1f%%" % (g_multi, g_tot, g_multi / g_tot * 100))
print("예측 분류 (개수): " + " · ".join("%s %d" % (k, v) for k, v in sorted(kind_cnt.items(), key=lambda x: -x[1])))
print()
print("최대 길이 오차  중앙값 |e| %.3f · 폭(±35%%) 밖 %.1f%% · 과대(e>0) 쪽 폭 밖 %.1f%% · 과소 쪽 %.1f%%" % (
    np.median(np.abs(E["e"])), out_rate(E["e"]), (E["e"] > BAND).mean() * 100, (E["e"] < -BAND).mean() * 100))
print("폭 밖 사진의 '가장 긴 예측' 종류:")
outk = {}
for r in R:
    if abs(r["e"]) > BAND: outk[r["kind"]] = outk.get(r["kind"], 0) + 1
n_out = sum(outk.values())
for k, v in sorted(outk.items(), key=lambda x: -x[1]):
    print("  %-10s %3d (%.0f%%)" % (k, v, v / n_out * 100))
print()
print("가상 수정             폭 밖 %         차이 (2σ)        중앙값 |e|")
b = out_rate(E["e"])
for nm, k in (("현재", "e"), ("뭉침 해소", "o1"), ("쪼개짐 해소", "o2"), ("범위 전부 (상한)", "o3")):
    v = out_rate(E[k])
    if k == "e":
        s = np.std([out_rate(E["e"][ix]) for ix in idx]) * 2
        print("  %-16s %6.1f      (기준, 2σ %.1f)       %.3f" % (nm, v, s, np.median(np.abs(E[k]))))
    else:
        d = [out_rate(E[k][ix]) - out_rate(E["e"][ix]) for ix in idx]
        print("  %-16s %6.1f      %+5.1f (%.1f)         %.3f" % (nm, v, v - b, 2 * np.std(d), np.median(np.abs(E[k]))))
