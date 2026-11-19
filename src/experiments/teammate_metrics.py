# -*- coding: utf-8 -*-
"""공동 연구자 기준 작은 손상 정탐률 · FP/image (공동 연구자 기록 '작은 손상 평가 기준' 재현).

  대상     dent / scratch / crack 정답, 마스크 면적 < 128² (val 626개)
  예측     신뢰도 0.25 이상
  정탐     같은 유형 예측과 마스크 IoU >= 0.5 (신뢰도 순 1:1)
  FP/image 정답과 짝지어지지 않은 예측 수 / 사진 수 (6종 전체)
재현 확인 (R0-a · R0-b · R9): 정탐률 47.4 · 45.5 · 48.2 (공동 연구자 47.3 · 44.9 · 48.6), FP 0.868 (공동 연구자 0.881)

사용: python teammate_metrics.py <기준 캐시> <노이즈용 캐시> <후보 캐시> ...
결과: results/experiments/teammate_metrics_val.json
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu
import evalkit as ek

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

TAU, N_BOOT = 0.25, 1000
SMALL = ("dent", "scratch", "crack")


def per_image(gt, cache_name):
    """사진마다 (작은 손상 정답 수, 정탐 수, FP 수)."""
    cats = {c["id"]: c["name"].strip().lower() for c in gt.coco.loadCats(gt.coco.getCatIds())}
    cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
    _, res = ek.run_pipeline(cache, gt, tau=TAU)
    by = {}
    for r in res:
        by.setdefault(r["image_id"], []).append(r)
    rows = {}
    for fn in gt.files:
        iid = gt.imgs[fn]["id"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[iid]))
        rles = [gt.coco.annToRLE(a) for a in anns]
        preds = sorted(by.get(iid, []), key=lambda p: -p["score"])
        P, A = len(preds), len(anns)
        ok = np.zeros((P, A), bool); I = np.zeros((P, A))
        if P and A:
            I = np.array(mu.iou([p["segmentation"] for p in preds], rles, [0] * A)).reshape(P, A)
            same = np.array([[p["category_id"] == a["category_id"] for a in anns] for p in preds], bool)
            ok = (I >= 0.5) & same
        used = [False] * A; npm = 0
        for i in range(P):
            c = [j for j in range(A) if ok[i, j] and not used[j]]
            if c:
                used[max(c, key=lambda j: I[i, j])] = True; npm += 1
        small = [j for j, a in enumerate(anns) if cats[a["category_id"]] in SMALL and a["area"] < 128 ** 2]
        rows[fn] = (len(small), sum(used[j] for j in small), P - npm)
    return rows


def summ(rows, files):
    n = sum(rows[f][0] for f in files); tp = sum(rows[f][1] for f in files); fp = sum(rows[f][2] for f in files)
    return np.array([tp / n * 100, fp / len(files)])


def main():
    base_n, noise_n, cands = sys.argv[1], sys.argv[2], sys.argv[3:]
    gt = ek.GT("val"); files = list(gt.files)
    rng = np.random.default_rng(0)
    boots = [rng.choice(files, len(files)) for _ in range(N_BOOT)]
    B = per_image(gt, base_n); b0 = summ(B, files); bb = np.array([summ(B, s) for s in boots])
    n0 = summ(per_image(gt, noise_n), files)
    out = {base_n: dict(hit=b0[0], fp=b0[1], n_gt=sum(B[f][0] for f in files)),
           "_noise": dict(cache=noise_n, hit=n0[0], fp=n0[1], train_noise=abs(b0[0] - n0[0]))}
    print("기준 %s  정탐률 %.1f  FP/image %.3f  (정답 %d)" % (base_n, b0[0], b0[1], out[base_n]["n_gt"]))
    print("노이즈용 %s  정탐률 %.1f  → 학습 노이즈 %.1f" % (noise_n, n0[0], out["_noise"]["train_noise"]))
    for cn in cands:
        C = per_image(gt, cn); c0 = summ(C, files)
        s2 = 2 * np.std(np.array([summ(C, s) for s in boots])[:, 0] - bb[:, 0])
        out[cn] = dict(hit=c0[0], fp=c0[1], diff=c0[0] - b0[0], boot2s=s2)
        print("%-45s 정탐률 %.1f (%+.1f, 부트2σ %.1f)  FP/image %.3f" % (cn, c0[0], c0[0] - b0[0], s2, c0[1]))
    json.dump(out, open(os.path.join(RESULTS_EXP, "teammate_metrics_val.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
