# -*- coding: utf-8 -*-
"""근접 사진 오경보 A4 — 가장 큰 예측 손상 면적 비율 f 로 근접 여부를 나눠 문턱값을 바꿈.
사전등록 docs/analysis/근접사진_오경보_사전등록.txt 'A4 사전등록'. 캐시만 씀.
사용 python -I src/analysis/closeup_gate.py
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from paths import CACHE, DATA, IMAGES, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402
import evalkit as ek  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
C = json.load(open(os.path.join(RESULTS_EXP, "closeup_fa.json"), encoding="utf-8"))
tA = {g: C[g]["tA"] for g in E.GROUPS}; tC = {g: C[g]["tC"] for g in E.GROUPS}
FA_LIM = {g: C[g]["CarDD"]["R0a오경보"] + C[g]["CarDD"]["오경보차2σ"] for g in E.GROUPS}


def feat(imgs):
    out = []
    for im in imgs:
        a = [float(mu.area(r)) / float(r["size"][0] * r["size"][1]) for k, c, r in im["preds"] if E.GROUP.get(k) in tA and c >= tA[E.GROUP[k]]]
        out.append(max(a) if a else 0.0)
    return np.array(out)


def load_aihub(sub, w):
    E.LBL = os.path.join(DATA, "aihub_full", sub, "labels")
    return E.load_aihub(json.load(open(os.path.join(CACHE, "cache_aihub%s_%s.json" % (sub, w)))))


def cardd(split, w):
    gt = ek.GT(split); name = "cache_%s_single_%s.json" % (split, w)
    ca = json.load(open(os.path.join(CACHE, name)))
    out = []
    for fn in gt.files:
        im = gt.imgs[fn]; H, W_ = im["height"], im["width"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        out.append(dict(fn=fn, gts=[(E.GROUP.get(gt.cats[a["category_id"]], "tire"), gt.coco.annToRLE(a)) for a in anns], preds=E.pred_list(ca.get(fn, []), H, W_)))
    return out


D = {}
for name, fn in (("A", lambda w: load_aihub("val3k", w)), ("B", lambda w: load_aihub("val3kB", w)), ("C", lambda w: cardd("val", w)), ("T", lambda w: cardd("test", w))):
    s4 = fn("cardd_s4_last"); r0 = fn("cardd_v8s_640_s42")
    Y, S = K.tables(s4); _, S0 = K.tables(r0)
    D[name] = dict(Y=Y, S=S, S0=S0, f=feat(s4))
rec = lambda y, s, t: 100 * float((s[y == 1] >= t).mean()) if (y == 1).any() else float("nan")
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())


def gated(d, g, f0):
    t = np.where(d["f"] >= f0, tC[g], tA[g])
    return d["Y"][g], d["S"][g], t


def score(d, g, f0):
    y, s, t = gated(d, g, f0)
    return 100 * float((s[y == 1] >= t[y == 1]).mean()), 100 * float((s[y == 0] >= t[y == 0]).mean())


grid = np.unique(np.r_[np.percentile(np.r_[D["A"]["f"], D["C"]["f"]], np.arange(0, 100, 1)), 1.01])
best = None
for f0 in grid:
    if any(score(D["C"], g, f0)[1] > FA_LIM[g] for g in E.GROUPS):
        continue
    loss = np.mean([rec(D["A"]["Y"][g], D["A"]["S"][g], tA[g]) - score(D["A"], g, f0)[0] for g in E.GROUPS])
    if best is None or loss < best[1]:
        best = (float(f0), float(loss))
print("고른 f0 = %s (val3k 찾기 손실 평균 %.1f%%p)" % (best and "%.2f%%" % (100 * best[0]), best[1] if best else float("nan")))
f0 = best[0] if best else 1.01
rng = np.random.default_rng(0)
res = dict(f0=f0, 묶음={})
for name, label in (("B", "AI Hub val3kB"), ("C", "CarDD val (고른 곳)"), ("T", "CarDD test (참고)")):
    d = D[name]; N = len(d["f"]); BS = [rng.integers(0, N, N) for _ in range(500)]
    print("\n== %s (%d장, 근접으로 본 사진 %.1f%%)" % (label, N, 100 * (d["f"] >= f0).mean()))
    for g in E.GROUPS:
        y, s, t = gated(d, g, f0); s0 = d["S0"][g]
        r_now, a_now = rec(y, s, tA[g]), fa(y, s, tA[g])
        r_g, a_g = score(d, g, f0)
        r0, a0 = rec(y, s0, .25), fa(y, s0, .25)
        dd = 2 * np.std([((s[i][y[i] == 1] >= t[i][y[i] == 1]).mean() - (s[i][y[i] == 1] >= tA[g]).mean()) * 100 for i in BS])
        print("  %-8s 찾기 R0-a %5.1f · S4 지금 %5.1f · 나눔 %5.1f (지금 대비 %+5.1f ±%.1f) | 오경보 R0-a %4.1f · 지금 %4.1f · 나눔 %4.1f" % (
            g, r0, r_now, r_g, r_g - r_now, dd, a0, a_now, a_g))
        res["묶음"].setdefault(g, {})[name] = dict(R0a찾기=r0, 지금찾기=r_now, 나눔찾기=r_g, 찾기차2σ=dd, R0a오경보=a0, 지금오경보=a_now, 나눔오경보=a_g)
json.dump(res, open(os.path.join(RESULTS_EXP, "closeup_gate.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
