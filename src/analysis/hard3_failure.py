# -*- coding: utf-8 -*-
"""dent · scratch · crack 실패 유형 분류.

사용
    python src/analysis/hard3_failure.py <split> <cache 이름>
    예) python src/analysis/hard3_failure.py val cache_val_640

입력은 src/experiments/cache_preds.py 가 저장한 예측(data/cache/<cache 이름>.json)이다.
모델을 직접 부르지 않으므로, 가중치가 바뀌면 캐시만 새로 만들어 같은 분석을 다시 돌린다.

문제 선정은 검증셋(val)으로 한다. 테스트셋은 개선 전후 비교에만 쓴다.

정답 하나(GT)의 결과 — 위에서부터 먼저 해당하는 것 하나
    정탐        같은 유형 예측과 마스크 IoU >= 0.5
    유형 혼동    다른 유형 예측과 IoU >= 0.5          (위치는 찾았고 이름을 틀림)
    쪼개짐      같은 유형 예측 2개 이상을 합치면 IoU >= 0.5
    뭉침        예측 하나가 이 정답을 덮으면서 다른 정답도 덮음 (여러 손상을 하나로)
    경계 부정확  같은 유형 예측과 IoU 0.1~0.5, 또는 같은 유형의 큰 예측이 정답의 절반 이상을 덮음
    다른 유형에 덮임  다른 유형 예측이 정답의 절반 이상을 덮거나 IoU 0.1 이상 (예: scratch 가 dent 예측 안에 묻힘)
    확신 부족    신뢰도 0.25 미만 예측이 IoU >= 0.5 로 찾았음 (임계값에 걸려 버려짐)
    완전 미탐    위 어느 것도 아님

예측 하나(신뢰도 >= 0.25)의 결과 — 정탐이 아닐 때
    유형 혼동 · 중복(이미 찾은 정답을 또 찾음) · 쪼개진 조각 · 뭉침 · 경계 부정확 ·
    다른 손상 영역 · 배경 오검출(어떤 정답과도 IoU < 0.1)
"""
import json, os, sys, collections, time
import numpy as np
import cv2
from pycocotools import mask as mu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
CACHE_NAME = sys.argv[2] if len(sys.argv) > 2 else "cache_%s_640" % SPLIT
TAU, M_IOU, NEAR = 0.25, 0.5, 0.1
HARD = ["dent", "scratch", "crack"]
S_TH, THIN = 128 ** 2, 0.25            # evalkit 과 같은 기준
BINS = [(0, 32 ** 2, "<32²"), (32 ** 2, 96 ** 2, "32²~96²"), (96 ** 2, 256 ** 2, "96²~256²"),
        (256 ** 2, 1e18, "≥256²")]
GT_TYPES = ["정탐", "유형 혼동", "쪼개짐", "뭉침", "경계 부정확", "다른 유형에 덮임", "확신 부족", "완전 미탐"]
FP_TYPES = ["유형 혼동", "중복", "쪼개진 조각", "뭉침", "경계 부정확", "다른 손상 영역", "배경 오검출"]
rng = np.random.default_rng(0)


def size_bin(a):
    for lo, hi, n in BINS:
        if lo <= a < hi: return n


def compact_of(seg):
    if len(seg) < 6: return None
    pts = np.array(seg, np.float32).reshape(-1, 2)
    ar, pe = cv2.contourArea(pts), cv2.arcLength(pts, True)
    return 4 * np.pi * ar / (pe * pe) if pe > 0 else None


def rle_of(polys, H, W):
    polys = [p for p in polys if len(p) >= 6]
    if not polys: return None
    return mu.merge(mu.frPyObjects(polys, H, W))


def inter_of(a, b, ra, rb, iou):
    # IoU 와 두 넓이에서 교집합 넓이를 되돌린다
    return iou * (a + b) / (1 + iou) if iou > 0 else 0.0


# ── 데이터 ────────────────────────────────────────────────
gt_j = json.load(open(os.path.join(ANN, "instances_%s2017.json" % SPLIT), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in gt_j["categories"]}
imgs = {im["id"]: im for im in gt_j["images"]}
per = collections.defaultdict(list)
for a in gt_j["annotations"]: per[a["image_id"]].append(a)
cache = json.load(open(os.path.join(CACHE, CACHE_NAME + ".json"), encoding="utf-8"))
print("%s · %s · 이미지 %d · 정답 %d" % (SPLIT, CACHE_NAME, len(imgs), len(gt_j["annotations"])))

GTR, FPR = [], []      # 정답 기록 / 오탐 기록
t0 = time.time()
for iid, im in imgs.items():
    fn, W, H = im["file_name"], im["width"], im["height"]
    G = []
    for a in per[iid]:
        segs = a["segmentation"] if isinstance(a["segmentation"], list) else []
        r = rle_of(segs, H, W)
        if r is None: continue
        G.append(dict(id=a["id"], cls=cats[a["category_id"]], rle=r, area=float(mu.area(r)),
                      compact=compact_of(max(segs, key=len)), bbox=a["bbox"]))
    P, PL = [], []
    for cls, conf, box, poly in cache.get(fn, []):
        r = rle_of([poly], H, W)
        if r is None: continue
        d = dict(cls=cls, conf=conf, rle=r, area=float(mu.area(r)), box=box, poly=poly)
        (P if conf >= TAU else PL).append(d)
    nG = len(G)
    I = mu.iou([p["rle"] for p in P], [g["rle"] for g in G], [0] * nG) if P and G else np.zeros((len(P), nG))
    IL = mu.iou([p["rle"] for p in PL], [g["rle"] for g in G], [0] * nG) if PL and G else np.zeros((len(PL), nG))
    I, IL = np.asarray(I).reshape(len(P), nG), np.asarray(IL).reshape(len(PL), nG)
    # 교집합 / 정답 넓이, 교집합 / 예측 넓이
    CG = np.zeros_like(I); CP = np.zeros_like(I)
    for pi, p in enumerate(P):
        for gi, g in enumerate(G):
            it = inter_of(p["area"], g["area"], None, None, I[pi, gi])
            CG[pi, gi] = it / g["area"] if g["area"] else 0
            CP[pi, gi] = it / p["area"] if p["area"] else 0

    # 1) 같은 유형 탐욕 매칭 (신뢰도 순, COCO 와 같은 방식)
    g_tp, p_tp = [None] * nG, [None] * len(P)
    for pi in sorted(range(len(P)), key=lambda k: -P[k]["conf"]):
        best, bg = M_IOU, -1
        for gi, g in enumerate(G):
            if g_tp[gi] is None and g["cls"] == P[pi]["cls"] and I[pi, gi] >= best:
                best, bg = I[pi, gi], gi
        if bg >= 0: g_tp[bg], p_tp[pi] = pi, bg

    # 2) 정답별 결과
    g_type, g_extra = [None] * nG, [dict() for _ in range(nG)]
    for gi, g in enumerate(G):
        same = [pi for pi in range(len(P)) if P[pi]["cls"] == g["cls"]]
        if g_tp[gi] is not None:
            g_type[gi] = "정탐"; continue
        other = [pi for pi in range(len(P)) if P[pi]["cls"] != g["cls"] and I[pi, gi] >= M_IOU]
        if other:
            pi = max(other, key=lambda k: I[k, gi])
            g_type[gi] = "유형 혼동"; g_extra[gi]["as"] = P[pi]["cls"]; continue
        parts = [pi for pi in same if CP[pi, gi] >= 0.5 and I[pi, gi] > 0]
        if len(parts) >= 2:
            u = mu.merge([P[pi]["rle"] for pi in parts])
            if float(mu.iou([u], [g["rle"]], [0])[0][0]) >= M_IOU:
                g_type[gi] = "쪼개짐"; g_extra[gi]["n"] = len(parts); continue
        cover = [pi for pi in same if CG[pi, gi] >= 0.5 and I[pi, gi] < M_IOU and
                 sum(1 for gj in range(nG) if gj != gi and G[gj]["cls"] == g["cls"] and CG[pi, gj] >= 0.5) >= 1]
        if cover:
            g_type[gi] = "뭉침"; continue
        near = [pi for pi in same if I[pi, gi] >= NEAR or CG[pi, gi] >= 0.5]
        if near:
            pi = max(same, key=lambda k: I[k, gi])
            g_type[gi] = "경계 부정확"
            g_extra[gi]["iou"] = float(I[pi, gi]); g_extra[gi]["ratio"] = P[pi]["area"] / g["area"]
            continue
        oth = [pi for pi in range(len(P)) if P[pi]["cls"] != g["cls"] and (I[pi, gi] >= NEAR or CG[pi, gi] >= 0.5)]
        if oth:
            pi = max(oth, key=lambda k: CG[k, gi])
            g_type[gi] = "다른 유형에 덮임"; g_extra[gi]["as"] = P[pi]["cls"]; continue
        low = [pl for pl in range(len(PL)) if PL[pl]["cls"] == g["cls"] and IL[pl, gi] >= M_IOU]
        if low:
            g_type[gi] = "확신 부족"; g_extra[gi]["conf"] = max(PL[pl]["conf"] for pl in low); continue
        g_type[gi] = "완전 미탐"
        lowany = [PL[pl]["conf"] for pl in range(len(PL)) if PL[pl]["cls"] == g["cls"] and IL[pl, gi] >= NEAR]
        g_extra[gi]["weak"] = max(lowany) if lowany else None

    for gi, g in enumerate(G):
        ov_other = [G[gj]["cls"] for gj in range(nG) if gj != gi and G[gj]["cls"] != g["cls"] and
                    float(mu.iou([g["rle"]], [G[gj]["rle"]], [0])[0][0]) > 0.0]
        GTR.append(dict(file=fn, id=g["id"], cls=g["cls"], type=g_type[gi], area=g["area"],
                        bin=size_bin(g["area"]), small=g["area"] < S_TH,
                        thin=(g["compact"] is not None and g["compact"] < THIN), compact=g["compact"],
                        n_same=sum(1 for x in G if x["cls"] == g["cls"]), n_gt=nG,
                        overlaps=sorted(set(ov_other)), bbox=g["bbox"], **g_extra[gi]))

    # 3) 오탐 결과
    for pi, p in enumerate(P):
        if p_tp[pi] is not None: continue
        row = I[pi] if nG else np.zeros(0)
        same = [gi for gi in range(nG) if G[gi]["cls"] == p["cls"]]
        oth = [gi for gi in range(nG) if G[gi]["cls"] != p["cls"]]
        if any(row[gi] >= M_IOU for gi in oth):
            t = "유형 혼동"; extra = dict(true=G[max(oth, key=lambda k: row[k])]["cls"])
        elif any(g_tp[gi] is not None and (row[gi] >= NEAR or CP[pi, gi] >= 0.5) for gi in same):
            t, extra = "중복", {}
        elif any(g_type[gi] == "쪼개짐" and CP[pi, gi] >= 0.5 for gi in same):
            t, extra = "쪼개진 조각", {}
        elif sum(1 for gi in same if CG[pi, gi] >= 0.5) >= 2:
            t, extra = "뭉침", {}
        elif any(row[gi] >= NEAR for gi in same):
            t, extra = "경계 부정확", {}
        elif any(row[gi] >= NEAR for gi in oth):
            t = "다른 손상 영역"; extra = dict(true=G[max(oth, key=lambda k: row[k])]["cls"])
        else:
            t, extra = "배경 오검출", {}
        FPR.append(dict(file=fn, cls=p["cls"], type=t, conf=p["conf"], area=p["area"],
                        box=p["box"], best_iou=float(row.max()) if nG else 0.0, **extra))
print("완료 %.0f초" % (time.time() - t0))


# ── 집계 ──────────────────────────────────────────────────
def boot_share(recs, key, val, n=1000):
    """이미지 단위 부트스트랩으로 비율의 95% 구간을 낸다."""
    by = collections.defaultdict(list)
    for r in recs: by[r["file"]].append(1 if r[key] == val else 0)
    fs = list(by); hit = np.array([sum(by[f]) for f in fs]); tot = np.array([len(by[f]) for f in fs])
    if tot.sum() == 0: return (0, 0, 0)
    ix = rng.integers(0, len(fs), (n, len(fs)))
    s = hit[ix].sum(1) / np.maximum(1, tot[ix].sum(1))
    return (hit.sum() / tot.sum() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100)


summ = dict(split=SPLIT, cache=CACHE_NAME, tau=TAU, gt={}, fp={}, by_attr={})
for c in HARD + ["(3종 합계)"]:
    rs = [r for r in GTR if (r["cls"] in HARD if c == "(3종 합계)" else r["cls"] == c)]
    summ["gt"][c] = dict(n=len(rs), types={t: dict(zip(("pct", "lo", "hi"), boot_share(rs, "type", t)),
                                                   cnt=sum(1 for r in rs if r["type"] == t)) for t in GT_TYPES})
    fs = [r for r in FPR if (r["cls"] in HARD if c == "(3종 합계)" else r["cls"] == c)]
    summ["fp"][c] = dict(n=len(fs), types={t: sum(1 for r in fs if r["type"] == t) for t in FP_TYPES})
# 유형 혼동의 방향
summ["confusion"] = collections.Counter("%s→%s" % (r["cls"], r["as"]) for r in GTR
                                        if r["type"] == "유형 혼동" and r["cls"] in HARD)
summ["fp_confusion"] = collections.Counter("%s(정답 %s)" % (r["cls"], r["true"]) for r in FPR
                                           if r["type"] in ("유형 혼동", "다른 손상 영역") and r["cls"] in HARD)
# 크기·형태별 정탐률
for c in HARD:
    rs = [r for r in GTR if r["cls"] == c]; d = {}
    for _, _, b in BINS:
        x = [r for r in rs if r["bin"] == b]
        d["크기 " + b] = (len(x), sum(r["type"] == "정탐" for r in x))
    for nm, f in [("얇음", lambda r: r["thin"]), ("얇지 않음", lambda r: not r["thin"]),
                  ("같은 유형 1개", lambda r: r["n_same"] == 1), ("같은 유형 2~3개", lambda r: 2 <= r["n_same"] <= 3),
                  ("같은 유형 4개+", lambda r: r["n_same"] >= 4),
                  ("다른 손상과 겹침", lambda r: bool(r["overlaps"])), ("겹침 없음", lambda r: not r["overlaps"])]:
        x = [r for r in rs if f(r)]
        d[nm] = (len(x), sum(r["type"] == "정탐" for r in x))
    summ["by_attr"][c] = d

out = os.path.join(RESULTS, "hard3_%s.json" % CACHE_NAME)
json.dump(dict(summary=summ, gt=GTR, fp=FPR), open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("->", out)
