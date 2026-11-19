# -*- coding: utf-8 -*-
"""AI Hub 샘플 평가 — 사전등록 docs/analysis/실사진_AIHub샘플_사전등록.txt 의 정의 그대로.

유형 묶음  scratch · dent · 깨짐(crack / glass shatter / lamp broken). 이격 · tire flat 은 채점에서 뺌.
(주)   사진 속 유형 찾기: 정답 유형마다 같은 묶음 예측(신뢰도 0.25 이상)이 사진에 하나라도 있나
(보조) 손상 하나 찾기: 정답마다 같은 묶음 예측과 마스크 IoU 0.1 이상 / 0.5 이상
기준   CarDD val · test (cache_{val,test}_ens_E2_m1b.json) 에 같은 정의
노이즈 사진 단위 부트스트랩 2σ
출력   results/aihub581_sample_eval.json + 화면 표
"""
import json, os, sys, glob, collections as C
import numpy as np
import cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from paths import *  # noqa: F401,F403,E402
import evalkit as ek  # noqa: E402

TAU = 0.25
GROUP = {"scratch": "scratch", "dent": "dent", "crack": "깨짐", "glass shatter": "깨짐", "lamp broken": "깨짐"}
AIHUB = {"Scratched": "scratch", "Crushed": "dent", "Breakage": "깨짐", "Separated": "이격"}
GROUPS = ["scratch", "dent", "깨짐"]
LBL = os.path.join(EXTERNAL, "aihub581_sample", "라벨링데이터", "TL_damage", "damage")


def rle(polys, H, W):
    mk = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mk, [np.array(q, np.float32).reshape(-1, 2).round().astype(np.int32) for q in polys if len(q) >= 6], 1)
    return mu.encode(np.asfortranarray(mk)) if mk.any() else None


def pred_list(cache_preds, H, W):
    out = []
    for cls, conf, box, poly in cache_preds:
        if conf < TAU:
            continue
        r = rle(ek._polys(poly), H, W)
        if r is not None:
            out.append((cls, conf, r))
    return out


def load_aihub(cache):
    imgs = []
    for f in sorted(glob.glob(os.path.join(LBL, "*.json"))):
        d = json.load(open(f, encoding="utf-8")); im = d["images"]; H, W = im["height"], im["width"]
        if im["file_name"] not in cache:
            continue
        gts = []
        for a in d["annotations"]:
            polys = [np.array(ring, np.float32).reshape(-1).tolist() for seg in a["segmentation"] for ring in seg]
            r = rle(polys, H, W)
            if r is not None:
                gts.append((AIHUB[a["damage"]], r))
        imgs.append(dict(fn=im["file_name"], src=d["info"]["name"], gts=gts, preds=pred_list(cache[im["file_name"]], H, W)))
    return imgs


def load_cardd(split):
    gt = ek.GT(split)
    cache = json.load(open(os.path.join(CACHE, "cache_%s_ens_E2_m1b.json" % split)))
    imgs = []
    for fn in gt.files:
        im = gt.imgs[fn]; H, W = im["height"], im["width"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        gts = [(GROUP.get(gt.cats[a["category_id"]], "tire"), gt.coco.annToRLE(a)) for a in anns]
        imgs.append(dict(fn=fn, src="cardd", gts=gts, preds=pred_list(cache.get(fn, []), H, W)))
    return imgs


def per_image(im):
    """사진 하나 → 유형별 (사진 유형 찾음 0/1, 손상 수, IoU0.1 찾음, IoU0.5 찾음) + 이격 자리 예측."""
    row = {}
    P = im["preds"]; pg = [GROUP.get(c, "tire") for c, _, _ in P]
    for g in GROUPS:
        G = [r for gg, r in im["gts"] if gg == g]
        if not G:
            continue
        Pg = [r for (c, _, r), x in zip(P, pg) if x == g]
        if Pg:
            iou = np.array(mu.iou(G, Pg, [0] * len(Pg))).reshape(len(G), len(Pg)).max(1)
        else:
            iou = np.zeros(len(G))
        row[g] = (int(bool(Pg)), len(G), int((iou >= 0.1).sum()), int((iou >= 0.5).sum()))
    # 이격 정답 자리에 무엇을 냈나 (아무 유형, IoU 0.1 이상 중 가장 큰 것)
    sep = []
    for gg, r in im["gts"]:
        if gg != "이격":
            continue
        best = None
        if P:
            iou = np.array(mu.iou([r], [p[2] for p in P], [0] * len(P))).reshape(-1)
            k = int(iou.argmax())
            if iou[k] >= 0.1:
                best = P[k][0]
        sep.append(best or "없음")
    row["_sep"] = sep
    # 정답(이격 포함 아무 유형) 과 전혀 안 겹치는 예측 수
    allg = [r for _, r in im["gts"]]
    if P and allg:
        ov = np.array(mu.iou([p[2] for p in P], allg, [0] * len(allg))).reshape(len(P), len(allg)).max(1)
        row["_fp"] = int((ov == 0).sum())
    else:
        row["_fp"] = len(P)
    return row


def summarize(rows):
    out = {}
    for g in GROUPS:
        r = [x[g] for x in rows if g in x]
        if not r:
            continue
        a = np.array(r)
        out[g] = dict(사진수=len(a), 사진유형찾기=100 * a[:, 0].mean(), 손상수=int(a[:, 1].sum()),
                      손상IoU01=100 * a[:, 2].sum() / a[:, 1].sum(), 손상IoU05=100 * a[:, 3].sum() / a[:, 1].sum())
    out["정답밖예측_장당"] = float(np.mean([x["_fp"] for x in rows]))
    return out


def boot(rows, n=1000, seed=0):
    rng = np.random.default_rng(seed); vals = C.defaultdict(list)
    for _ in range(n):
        s = summarize([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        for g in GROUPS:
            if g in s:
                for k in ("사진유형찾기", "손상IoU01", "손상IoU05"):
                    vals[(g, k)].append(s[g][k])
    return {k: 2 * float(np.std(v)) for k, v in vals.items()}


if __name__ == "__main__":
    cache = json.load(open(os.path.join(CACHE, "cache_aihub581_sample_E2m1b.json"), encoding="utf-8"))
    sets = {"CarDD val": load_cardd("val"), "CarDD test": load_cardd("test")}
    ah = load_aihub(cache)
    sets["AI Hub 전체"] = ah
    sets["AI Hub 쏘카"] = [x for x in ah if x["src"] == "socar"]
    sets["AI Hub 정비업체"] = [x for x in ah if x["src"] == "external"]
    res = {}
    for name, imgs in sets.items():
        rows = [per_image(im) for im in imgs]
        s = summarize(rows); b = boot(rows)
        res[name] = dict(사진=len(imgs), 요약=s, 노이즈2σ={"%s|%s" % k: v for k, v in b.items()},
                         이격자리=C.Counter(v for x in rows for v in x["_sep"]).most_common())
        print("\n== %s (%d장)  정답 밖 예측 %.2f/장" % (name, len(imgs), s["정답밖예측_장당"]))
        print("  묶음      사진수  사진유형찾기        손상수  IoU0.1             IoU0.5")
        for g in GROUPS:
            if g in s:
                t = s[g]
                print("  %-8s %5d   %5.1f ±%4.1f      %5d   %5.1f ±%4.1f      %5.1f ±%4.1f" % (
                    g, t["사진수"], t["사진유형찾기"], b[(g, "사진유형찾기")], t["손상수"],
                    t["손상IoU01"], b[(g, "손상IoU01")], t["손상IoU05"], b[(g, "손상IoU05")]))
        if res[name]["이격자리"]:
            print("  이격 정답 자리 예측:", res[name]["이격자리"])
    json.dump(res, open(os.path.join(RESULTS, "aihub581_sample_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
