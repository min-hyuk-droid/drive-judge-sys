# -*- coding: utf-8 -*-
"""작은 손상 새 지표 — 찾기율과 마스크 정확도 (손상 단위로 세는 지표).

정의는 docs/analysis/작은손상_새지표_사전등록.txt 를 따른다.
  짝짓기   신뢰도 0.25 이상 예측을 신뢰도 순으로, 같은 유형·박스 IoU >= 0.5 인 정답과 1:1
  찾기율   구간별 짝지어진 정답 비율
  마스크   구간별 짝지어진 정답의 마스크 IoU 평균 (원본 해상도)
  오탐/장  짝지어지지 않은 예측 수 / 사진 수

사용
    python small_metrics.py <split> <기준 캐시> <노이즈용 캐시> [<후보 캐시> ...] [--out <이름>]
    후보를 주지 않으면 노이즈만 잰다. 결과 small_metrics_<split>_<이름>.txt
    '<128²' 두 줄은 XS+S 합친 값 (공동 연구자 정탐률과 범위 맞춤, 판정 주 지표 아님)
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu
import evalkit as ek

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

TAU = 0.25
BINS = [("XS", 0, 64 ** 2), ("S", 64 ** 2, 128 ** 2), ("L", 128 ** 2, 1e18)]
N_BOOT = 1000


def _bin(area):
    return next(i for i, (_, lo, hi) in enumerate(BINS) if lo <= area < hi)


def per_image(gt, cache_name):
    """사진마다 [구간별 정답 수, 짝 수, 마스크 IoU 합] 과 오탐 수."""
    cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
    _, res = ek.run_pipeline(cache, gt, tau=TAU)
    by_img = {}
    for r in res:
        by_img.setdefault(r["image_id"], []).append(r)
    rows = {}
    for fn in gt.files:
        im = gt.imgs[fn]; iid = im["id"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[iid]))
        g_rle = [gt.coco.annToRLE(a) for a in anns]
        g_box = [a["bbox"] for a in anns]
        g_cls = [a["category_id"] for a in anns]
        g_bin = [_bin(a["area"]) for a in anns]
        preds = sorted(by_img.get(iid, []), key=lambda p: -p["score"])
        used = [False] * len(anns)
        n = np.zeros(len(BINS)); tp = np.zeros(len(BINS)); iou_sum = np.zeros(len(BINS)); fp = 0
        for b in g_bin:
            n[b] += 1
        for p in preds:
            pb = mu.toBbox(p["segmentation"]).tolist()
            cand = [i for i in range(len(anns)) if not used[i] and g_cls[i] == p["category_id"]]
            if cand:
                ious = mu.iou([pb], [g_box[i] for i in cand], [0] * len(cand))[0]
                k = int(np.argmax(ious))
                if ious[k] >= 0.5:
                    gi = cand[k]; used[gi] = True
                    tp[g_bin[gi]] += 1
                    iou_sum[g_bin[gi]] += float(mu.iou([p["segmentation"]], [g_rle[gi]], [0])[0][0])
                    continue
            fp += 1
        rows[fn] = (n, tp, iou_sum, fp)
    return rows


def summarize(rows, files):
    n = sum(rows[f][0] for f in files); tp = sum(rows[f][1] for f in files)
    s = sum(rows[f][2] for f in files); fp = sum(rows[f][3] for f in files)
    with np.errstate(invalid="ignore", divide="ignore"):
        hit = tp / n * 100; miou = s / tp * 100
        # XS+S 를 합친 '작은 손상 <128²' (공동 연구자 정탐률과 같은 범위)
        small = [tp[:2].sum() / n[:2].sum() * 100, s[:2].sum() / tp[:2].sum() * 100]
    return np.concatenate([hit, miou, small, [fp / len(files)]])


LABELS = ["찾기율 XS", "찾기율 S", "찾기율 L", "마스크 XS", "마스크 S", "마스크 L",
          "찾기율 <128²", "마스크 <128²", "오탐/장"]
MAIN = {"찾기율 XS", "찾기율 S", "마스크 XS", "마스크 S"}


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:   # 결과 파일 이름 (없으면 noise / all)
        k = args.index("--out"); out = args[k + 1]; del args[k:k + 2]
    split, base_n, noise_n, cands = args[0], args[1], args[2], args[3:]
    gt = ek.GT(split)
    files = list(gt.files)
    rng = np.random.default_rng(0)
    boots = [rng.choice(files, len(files)) for _ in range(N_BOOT)]
    B = per_image(gt, base_n); N = per_image(gt, noise_n)
    b0, n0 = summarize(B, files), summarize(N, files)
    tn = np.abs(b0 - n0)
    bb = np.array([summarize(B, s) for s in boots])
    nb = np.array([summarize(N, s) for s in boots])
    L = ["%s · 신뢰도 %.2f · 기준 %s · 노이즈용 %s · 부트스트랩 %d회" % (split, TAU, base_n, noise_n, N_BOOT), ""]
    n_gt = sum(B[f][0] for f in files)
    L.append("정답 수  XS %d · S %d · L %d" % tuple(n_gt))
    L.append("")
    L.append("노이즈 (R0-a vs R0-b)")
    L.append("%-10s %8s %8s %10s %12s" % ("지표", "기준", "노이즈용", "학습노이즈", "부트2σ(b-a)"))
    s2_noise = 2 * np.nanstd(nb - bb, axis=0)
    for i, lbl in enumerate(LABELS):
        L.append("%-10s %8.2f %8.2f %10.2f %12.2f%s" % (lbl, b0[i], n0[i], tn[i], s2_noise[i], "  (주)" if lbl in MAIN else ""))
    L.append("")
    summary = {}
    for cn in cands:
        C = per_image(gt, cn)
        c0 = summarize(C, files)
        cb = np.array([summarize(C, s) for s in boots])
        s2 = 2 * np.nanstd(cb - bb, axis=0)
        fp_up = c0[-1] - b0[-1] > 0.2
        L.append("후보 %s" % cn)
        L.append("%-10s %8s %8s %9s %10s %8s  판정" % ("지표", "기준", "후보", "후보-기준", "학습노이즈", "부트2σ"))
        rows = {}
        for i, lbl in enumerate(LABELS):
            d = c0[i] - b0[i]
            if lbl == "오탐/장":
                v = "늘어남 (+0.2 초과)" if fp_up else "기준 이내"
                L.append("%-10s %8.2f %8.2f %+9.2f %10s %8s  %s" % (lbl, b0[i], c0[i], d, "", "", v))
            else:
                thr = max(tn[i], s2[i])
                v = "개선" if d > thr else ("악화" if d < -thr else "노이즈 이내")
                if v == "개선" and lbl.startswith("찾기율") and fp_up:
                    v = "개선 아님 (오탐 증가)"
                L.append("%-10s %8.2f %8.2f %+9.2f %10.2f %8.2f  %s%s" % (lbl, b0[i], c0[i], d, tn[i], s2[i], v,
                                                                         "   (주)" if lbl in MAIN else ""))
            rows[lbl] = dict(base=b0[i], cand=c0[i], diff=d, train_noise=tn[i],
                             boot2s=None if lbl == "오탐/장" else s2[i], verdict=v)
        L.append("")
        summary[cn] = rows
    txt = "\n".join(L); print(txt)
    tag = out or ("noise" if not cands else "all")
    open(os.path.join(RESULTS_EXP, "small_metrics_%s_%s.txt" % (split, tag)), "w", encoding="utf-8").write(txt)
    json.dump(summary, open(os.path.join(RESULTS_EXP, "small_metrics_%s_%s.json" % (split, tag)), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
