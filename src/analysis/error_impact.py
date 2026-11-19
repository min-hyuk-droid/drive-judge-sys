# -*- coding: utf-8 -*-
"""탐지 오류가 최종 결과물(등급 · 수리 판정 · 손상 점수)에 주는 영향 — 가상 수정 분석.

최종 구성(E2+M1-b, 신뢰도 0.25) 예측에서 오류를 한 종류씩 정답으로 바꿔 놓고 결과물 지표가
얼마나 좋아지는지 잰다. 많이 좋아지는 오류가 결과물을 망치는 주범이다.

  짝짓기   신뢰도 순, 같은 유형 · 마스크 IoU >= 0.5, 1:1 (공동 연구자 정탐 기준과 같음)
  가상 수정
    FP_겹침   정답과 겹치는데 짝이 안 된 예측 제거 (중복 · 뭉침 · 경계가 크게 어긋난 예측 = 범위 문제)
    FP_배경   정답과 전혀 안 겹치는 예측 제거 (배경 오검출)
    유형     다른 유형 정답과 IoU >= 0.5 인 예측의 유형을 고침
    경계     짝지어진 예측의 마스크를 정답 마스크로 바꿈 (찾은 손상의 경계 오차)
    미탐_작은  짝 없는 정답 중 128² 미만을 추가 (문제 A)
    미탐_큰   짝 없는 정답 중 128² 이상을 추가
  결과물 지표 (사진 단위, 정답이 있는 사진 전부, 예측이 없으면 면적 0 · 판정 '없음')
    등급≠      손상 면적 비율(겹침은 한 번만) 3등급이 정답과 다름
    수리≠      최우선 유형 규칙(crack > dent > scratch > 나머지)의 수리 방식이 정답과 다름
    면적오차    |log(예측 면적 / 정답 면적)| 중앙값
    점수오차    D3-A 재구성 점수 |예측 - 정답| 평균 (0~1)
  D3-A 재구성 (공동 연구자 기록 4.4절 공식, 정규화 세부는 근사)
    점수 = 0.7 · 면적 백분위 + 0.3 · 개수 점수
    면적 백분위 = train 정답 사진들의 손상 면적 비율 분포에서의 백분위
    개수 점수 = 0.5 · log(1+전체 개수)/log(1+c95) + 0.5 · log(1+같은 유형 최대 개수)/log(1+s95), 1 로 자름
               (c95, s95 = train 정답의 95 백분위)
사용: python src/analysis/error_impact.py <split> [캐시 이름]
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402

SPLIT = sys.argv[1]
CACHE_NAME = sys.argv[2] if len(sys.argv) > 2 else "cache_%s_ens_E2_m1b" % SPLIT
N_BOOT = 500


def img_ratio(rles, WH):
    return float(mu.area(mu.merge(rles))) / WH * 100 if rles else 0.0


def repair(classes):
    if not classes:
        return "없음"
    sev = next((c for c in ek.PRIORITY if c in classes), sorted(classes)[0])
    return ek.REPAIR.get(sev, "-")


# ── D3-A 재구성 기준 (train 정답)
tr = ek.GT("train")
tr_ratio, tr_cnt, tr_same = [], [], []
for fn in tr.files:
    im = tr.imgs[fn]; anns = tr.coco.loadAnns(tr.coco.getAnnIds(imgIds=[im["id"]]))
    if not anns:
        continue
    tr_ratio.append(img_ratio([tr.coco.annToRLE(a) for a in anns], im["width"] * im["height"]))
    tr_cnt.append(len(anns))
    cc = {}
    for a in anns:
        cc[a["category_id"]] = cc.get(a["category_id"], 0) + 1
    tr_same.append(max(cc.values()))
tr_ratio = np.sort(tr_ratio)
C95, S95 = np.percentile(tr_cnt, 95), np.percentile(tr_same, 95)


def d3a(ratio, items):
    if not items:
        return 0.0
    ext = np.searchsorted(tr_ratio, ratio, side="right") / len(tr_ratio)
    cc = {}
    for c, _ in items:
        cc[c] = cc.get(c, 0) + 1
    m = 0.5 * min(1, np.log1p(len(items)) / np.log1p(C95)) + 0.5 * min(1, np.log1p(max(cc.values())) / np.log1p(S95))
    return 0.7 * ext + 0.3 * m


# ── 예측 · 정답 준비
gt = ek.GT(SPLIT)
cache = json.load(open(os.path.join(CACHE, CACHE_NAME + ".json")))
_, res = ek.run_pipeline(cache, gt, tau=0.25, need_rle=True)
by = {}
for r in res:
    by.setdefault(r["image_id"], []).append(r)

IMGS = []
for fn in gt.files:
    im = gt.imgs[fn]; WH = im["width"] * im["height"]
    anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
    if not anns:
        continue
    G = [dict(cls=gt.cats[a["category_id"]], rle=gt.coco.annToRLE(a), area=a["area"]) for a in anns]
    P = [dict(cls=gt.cats[p["category_id"]], rle=p["segmentation"], conf=p["score"])
         for p in sorted(by.get(im["id"], []), key=lambda p: -p["score"])]
    I = np.array(mu.iou([p["rle"] for p in P], [g["rle"] for g in G], [0] * len(G))).reshape(len(P), len(G)) if P else np.zeros((0, len(G)))
    used = [False] * len(G); pm = [-1] * len(P)
    for i, p in enumerate(P):
        cand = [j for j in range(len(G)) if not used[j] and G[j]["cls"] == p["cls"] and I[i, j] >= 0.5]
        if cand:
            j = max(cand, key=lambda j: I[i, j]); used[j] = True; pm[i] = j
    kind = []
    for i, p in enumerate(P):
        if pm[i] >= 0:
            kind.append("tp")
        elif any(I[i, j] >= 0.5 and G[j]["cls"] != p["cls"] and not used[j] for j in range(len(G))):
            kind.append("cls")
        elif (I[i] > 0).any() if len(G) else False:
            kind.append("fp_overlap")
        else:
            kind.append("fp_bg")
    IMGS.append(dict(WH=WH, G=G, P=P, I=I, pm=pm, kind=kind, used=used))


def apply(d, fixes):
    """가상 수정을 적용한 (클래스, rle) 목록."""
    out = []; covered = set(j for j in d["pm"] if j >= 0)
    for i, p in enumerate(d["P"]):
        k = d["kind"][i]
        if k == "fp_overlap" and "FP_겹침" in fixes: continue
        if k == "fp_overlap" and "범위" in fixes:
            # 범위를 바로잡음: 이 예측이 덮고 있는 같은 유형 정답들로 교체 (뭉침 → 각각, 경계 → 정답 경계, 중복 → 이미 덮인 정답이면 제거)
            js = [j for j in range(len(d["G"])) if d["I"][i, j] > 0 and d["G"][j]["cls"] == p["cls"]]
            new_js = [j for j in js if j not in covered]
            for j in new_js:
                covered.add(j); out.append((d["G"][j]["cls"], d["G"][j]["rle"]))
            if not js:
                out.append((p["cls"], p["rle"]))   # 같은 유형 정답과 안 겹침 → 유형 문제라 그대로 둠
            continue
        if k == "fp_bg" and "FP_배경" in fixes: continue
        if k == "cls" and "유형" in fixes:
            j = max((j for j in range(len(d["G"])) if d["I"][i, j] >= 0.5), key=lambda j: d["I"][i, j])
            covered.add(j)
            out.append((d["G"][j]["cls"], d["G"][j]["rle"] if "경계" in fixes else p["rle"])); continue
        if k == "tp" and "경계" in fixes:
            out.append((p["cls"], d["G"][d["pm"][i]]["rle"])); continue
        out.append((p["cls"], p["rle"]))
    for j, g in enumerate(d["G"]):
        if j in covered: continue
        if g["area"] < 128 ** 2 and "미탐_작은" in fixes: out.append((g["cls"], g["rle"]))
        if g["area"] >= 128 ** 2 and "미탐_큰" in fixes: out.append((g["cls"], g["rle"]))
    return out


def per_image(fixes):
    rows = []
    for d in IMGS:
        g_items = [(g["cls"], g["rle"]) for g in d["G"]]
        p_items = apply(d, fixes)
        gr, pr = img_ratio([r for _, r in g_items], d["WH"]), img_ratio([r for _, r in p_items], d["WH"])
        rows.append((int(ek.grade(gr) != ek.grade(pr)),
                     int(repair({c for c, _ in g_items}) != repair({c for c, _ in p_items})),
                     abs(np.log((pr + 1e-3) / (gr + 1e-3))),
                     abs(d3a(gr, g_items) - d3a(pr, p_items)),
                     int(len(g_items) != len(p_items))))
    return np.array(rows, float)


def summ(R, idx=None):
    R = R if idx is None else R[idx]
    return np.array([R[:, 0].mean() * 100, R[:, 1].mean() * 100, np.median(R[:, 2]), R[:, 3].mean(), R[:, 4].mean() * 100])


SCEN = [("현재 (E2+M1-b)", ()),
        ("FP_배경 제거", ("FP_배경",)),
        ("FP_겹침 제거 (중복·뭉침·큰 경계 오차)", ("FP_겹침",)),
        ("유형 혼동 고침", ("유형",)),
        ("경계 (찾은 손상 마스크 = 정답)", ("경계",)),
        ("미탐_작은 추가 (문제 A)", ("미탐_작은",)),
        ("미탐_큰 추가", ("미탐_큰",)),
        ("범위 바로잡기 (뭉침·중복·큰 경계 오차 → 정답 범위)", ("범위",)),
        ("범위 전부 (범위 바로잡기 + 경계)", ("범위", "경계")),
        ("전부 고침", ("FP_배경", "범위", "유형", "경계", "미탐_작은", "미탐_큰"))]
rng = np.random.default_rng(0)
B = [rng.integers(0, len(IMGS), len(IMGS)) for _ in range(N_BOOT)]
base = per_image(())
kinds = {}
for d in IMGS:
    for k in d["kind"]:
        kinds[k] = kinds.get(k, 0) + 1
miss_s = sum(1 for d in IMGS for j, g in enumerate(d["G"]) if not d["used"][j] and g["area"] < 128 ** 2)
miss_b = sum(1 for d in IMGS for j, g in enumerate(d["G"]) if not d["used"][j] and g["area"] >= 128 ** 2)
L = ["%s · %s · 신뢰도 0.25 · 정답 있는 사진 %d장 · 부트스트랩 %d회" % (SPLIT, CACHE_NAME, len(IMGS), N_BOOT),
     "예측 분류: 정탐 %d · 유형 혼동 %d · FP_겹침 %d · FP_배경 %d  |  미탐: 작은 %d · 큰 %d" %
     (kinds.get("tp", 0), kinds.get("cls", 0), kinds.get("fp_overlap", 0), kinds.get("fp_bg", 0), miss_s, miss_b), "",
     "%-34s %16s %16s %12s %16s %10s" % ("가상 수정", "등급≠ %", "수리≠ %", "면적오차", "점수오차(D3-A)", "개수≠ %")]
b0 = summ(base)
for name, fx in SCEN:
    R = per_image(fx); c0 = summ(R)
    if not fx:
        L.append("%-34s %16.1f %16.1f %12.3f %16.3f %10.1f" % (name, *c0)); continue
    d = np.array([summ(R, i) - summ(base, i) for i in B]); s2 = 2 * d.std(axis=0)
    L.append("%-34s %7.1f (%+5.1f±%.1f) %6.1f (%+5.1f±%.1f) %5.3f (%+.3f) %7.3f (%+.3f±%.3f) %5.1f (%+.1f)" %
             (name, c0[0], c0[0] - b0[0], s2[0], c0[1], c0[1] - b0[1], s2[1], c0[2], c0[2] - b0[2],
              c0[3], c0[3] - b0[3], s2[3], c0[4], c0[4] - b0[4]))
txt = "\n".join(L); print(txt)
open(os.path.join(RESULTS_EXP, "error_impact_%s.txt" % SPLIT), "w", encoding="utf-8").write(txt)
