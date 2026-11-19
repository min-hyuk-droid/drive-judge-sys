# -*- coding: utf-8 -*-
"""손상 크기 × 유형별 mask AP (난이도 확인용).

정답 마스크 면적으로 구간을 나누고, 구간마다 COCO 방식으로 AP 를 잰다.
신뢰도 필터 없이 전 예측을 쓴다 (논문 비교와 같은 방식).
구간별 정답 개수를 같이 적는다. 개수가 적은 칸은 흔들림이 크다.

사용
    python src/analysis/size_class_ap.py <split> <캐시 이름> [<캐시 이름> ...]
    예) python src/analysis/size_class_ap.py val cache_val_640_cardd_v8s_640_s42
"""
import json, os, sys, contextlib, io, collections
import numpy as np
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evalkit as ek
from paths import *  # noqa: F401,F403

BINS = [("<32²", 0, 32**2), ("32²~64²", 32**2, 64**2), ("64²~128²", 64**2, 128**2),
        ("128²~256²", 128**2, 256**2), ("≥256²", 256**2, 1e10)]

def run(split, name, gt):
    cache = json.load(open(os.path.join(CACHE, name + ".json")))
    _, res = ek.run_pipeline(cache, gt, tau=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt.coco, gt.coco.loadRes(res), "segm")
        E.params.areaRng = [[0, 1e10]] + [[lo, hi] for _, lo, hi in BINS]
        E.params.areaRngLbl = ["all"] + [b[0] for b in BINS]
        E.evaluate(); E.accumulate()
    prec = E.eval["precision"]                      # [T, R, K, A, M]
    out = {}
    for k, cid in enumerate(E.params.catIds):
        cls = gt.cats[cid]
        out[cls] = []
        for a in range(len(E.params.areaRng)):
            p = prec[:, :, k, a, -1]; p = p[p > -1]
            out[cls].append(float(p.mean() * 100) if p.size else float("nan"))
    allk = []
    for a in range(len(E.params.areaRng)):
        p = prec[:, :, :, a, -1]; p = p[p > -1]
        allk.append(float(p.mean() * 100) if p.size else float("nan"))
    out["(6종 평균)"] = allk
    return out

def counts(gt):
    c = collections.defaultdict(lambda: [0] * (len(BINS) + 1))
    for a in gt.j["annotations"]:
        cls = gt.cats[a["category_id"]]
        for i, (_, lo, hi) in enumerate(BINS):
            if lo <= a["area"] < hi:
                c[cls][i + 1] += 1; c["(6종 평균)"][i + 1] += 1
        c[cls][0] += 1; c["(6종 평균)"][0] += 1
    return c

if __name__ == "__main__":
    split, names = sys.argv[1], sys.argv[2:]
    gt = ek.GT(split)
    N = counts(gt)
    order = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat", "(6종 평균)"]
    res_all = {}
    L = []
    for name in names:
        R = run(split, name, gt); res_all[name] = R
        L.append("%s · %s · mask AP (전 예측) · 괄호 = 정답 개수" % (split, name))
        L.append("%-14s" % "" + "".join("%16s" % h for h in ["전체"] + [b[0] for b in BINS]))
        for cls in order:
            L.append("%-14s" % cls + "".join("%9.1f (%4d)" % (v, n) for v, n in zip(R[cls], N[cls])))
        L.append("")
    txt = "\n".join(L); print(txt)
    os.makedirs(os.path.join(RESULTS, "experiments"), exist_ok=True)
    base = os.path.join(RESULTS, "experiments", "size_class_ap_%s" % split)
    open(base + ".txt", "w", encoding="utf-8").write(txt)
    json.dump(dict(bins=[b[0] for b in BINS], counts=N, ap=res_all), open(base + ".json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # 그림: 유형별 막대 (x = 크기 구간)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Malgun Gothic", "HCR Dotum", "NanumGothic"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    plt.rcParams["axes.unicode_minus"] = False
    R = res_all[names[0]]
    cls6 = order[:6]
    x = np.arange(len(BINS)); w = 0.13
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, cls in enumerate(cls6):
        v = [R[cls][j + 1] for j in range(len(BINS))]
        bars = ax.bar(x + (i - 2.5) * w, np.nan_to_num(v), w, label=cls)
        for j, b in enumerate(bars):
            n = N[cls][j + 1]
            if n < 20:
                b.set_hatch("//"); b.set_alpha(0.45)
    ax.plot(x, [R["(6종 평균)"][j + 1] for j in range(len(BINS))], "k-o", lw=2, label="6종 평균")
    ax.set_xticks(x); ax.set_xticklabels(["%s\n(정답 %d개)" % (b[0], N["(6종 평균)"][j + 1]) for j, b in enumerate(BINS)])
    ax.set_ylabel("mask AP"); ax.set_xlabel("정답 손상 면적 (원본 픽셀)")
    ax.set_title("%s · 손상 크기 × 유형별 AP (%s) · 빗금 = 정답 20개 미만" % (split, names[0]))
    ax.legend(ncol=4, fontsize=9); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    png = os.path.join(RESULTS, "figures", "size_class_ap_%s.png" % split)
    fig.savefig(png, dpi=150); print("그림:", png)
