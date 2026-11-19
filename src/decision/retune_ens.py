# -*- coding: utf-8 -*-
"""웹 문턱값을 S4+s4b 앙상블용으로 다시 맞춤 — S4 때와 같은 세 규칙 (docs/analysis/S4앙상블_사전등록.txt '웹 반영')

TH_OUT     : AI Hub val3k+val3kB 6,000장에서 R0-a(0.25) 와 오경보 장 수를 맞춤 (aihub_test_eval th 와 같음)
TH_REVIEW  : dent · 깨짐 = retune_s4 규칙 (E2 CarDD val 0.6 의 정밀도 P* 이상이 되는 가장 낮은 값을 val3k 에서, val3kB 확인)
             scratch  = E1 규칙 (CarDD val '확실' 오경보가 R0-a(0.6) 6.6% 와 같아지는 값, CarDD test 에서 R0-a + 2σ 이하 확인)
캐시만 씀 (CarDD test s4b 캐시는 없으면 만듦). 검사 절반 안 씀. 출력 results/experiments/retune_ens.json
사용  python -E -s src/decision/retune_ens.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "analysis"), os.path.join(HERE, "..", "experiments")):
    sys.path.insert(0, p)
from paths import CACHE, DATA, IMAGES, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402
import evalkit as ek  # noqa: E402
import run_photo as rp  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
W0, W4, W4B = "cardd_v8s_640_s42", "cardd_s4_last", "cardd_s4b_last"
FULL = os.path.join(DATA, "aihub_full")


def ens(a, b):
    return {fn: [p for p in rp.ensemble([a.get(fn, []), b.get(fn, [])]) if p[1] >= 0.05] for fn in a}


def ld(name):
    return json.load(open(os.path.join(CACHE, name), encoding="utf-8"))


def aihub(sub):
    E.LBL = os.path.join(FULL, sub, "labels")
    c0 = ld("cache_aihub%s_%s.json" % (sub, W0))
    ce = ens(ld("cache_aihub%s_%s.json" % (sub, W4)), ld("cache_aihub%s_%s.json" % (sub, W4B)))
    (Y, S0), (_, SE) = K.tables(E.load_aihub(c0)), K.tables(E.load_aihub(ce))
    return Y, S0, SE


def cardd_imgs(split, cache):
    gt = ek.GT(split); imgs = []
    for fn in gt.files:
        im = gt.imgs[fn]; H, W = im["height"], im["width"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        imgs.append(dict(fn=fn, src="cardd", gts=[(E.GROUP.get(gt.cats[a["category_id"]], "tire"), gt.coco.annToRLE(a)) for a in anns],
                         preds=E.pred_list(cache.get(fn, []), H, W)))
    return imgs


def cardd(split):
    gt = ek.GT(split)
    paths = [os.path.join(IMAGES[split], f) for f in gt.files]
    c = {w: P.predict(w, paths, os.path.join(CACHE, "cache_%s_single_%s.json" % (split, w))) for w in (W0, W4, W4B)}
    (Y, S0), (_, SE) = K.tables(cardd_imgs(split, c[W0])), K.tables(cardd_imgs(split, ens(c[W4], c[W4B])))
    return Y, S0, SE


A, B = aihub("val3k"), aihub("val3kB")
CV, CT = cardd("val"), cardd("test")
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())
sure = lambda y, s, t: 100 * float((s[y == 1] >= t).mean())


def prec(y, s, t):
    k = s >= t
    return (100 * float(y[k].mean()) if k.sum() else float("nan")), int(k.sum())


Yc, Sc = K.tables(E.load_cardd("val"))   # E2+M1-b CarDD val (P* 기준, retune_s4 와 같음)
PREV = json.load(open(os.path.join(RESULTS_EXP, "retune_s4.json"), encoding="utf-8"))
rng = np.random.default_rng(0)
BB = [rng.integers(0, 3000, 3000) for _ in range(500)]
BT = [rng.integers(0, len(CT[0]["scratch"]), len(CT[0]["scratch"])) for _ in range(500)]
res = {}
for g in E.GROUPS:
    Y6 = np.r_[A[0][g], B[0][g]]; S06 = np.r_[A[1][g], B[1][g]]; SE6 = np.r_[A[2][g], B[2][g]]
    n = int(((S06 >= 0.25) & (Y6 == 0)).sum()); neg = np.sort(SE6[Y6 == 0])[::-1]
    tout = float(max(neg[n], 0.05)) if n < len(neg) else 0.05
    r = dict(TH_OUT=tout)
    if g == "scratch":
        target = fa(CV[0][g], CV[1][g], 0.6)
        cand = np.unique(CV[2][g][CV[2][g] >= tout])
        t = next(float(c) for c in cand if fa(CV[0][g], CV[2][g], c) <= target)
        ft, f0 = fa(CT[0][g], CT[2][g], t), fa(CT[0][g], CT[1][g], 0.6)
        sd = 2 * np.std([fa(CT[0][g][i], CT[2][g][i], t) - fa(CT[0][g][i], CT[1][g][i], 0.6) for i in BT])
        ok = ft - f0 <= sd
        r.update(규칙="E1", TH_REVIEW=t if ok else None, CarDDval확실오경보=fa(CV[0][g], CV[2][g], t), R0a_val=target,
                 CarDDtest확실오경보=ft, R0a_test=f0, 차2σ=sd, 통과=bool(ok),
                 AIHub_B_확실비율=sure(B[0][g], B[2][g], t), AIHub_B_확실오경보=fa(B[0][g], B[2][g], t))
        print("%-8s TH_OUT %.3f | E1 '확실' %.3f: CarDD val 오경보 %.1f (R0-a %.1f) · test %.1f (R0-a %.1f, 차 %+.1f ±%.1f) %s | val3kB '확실' 비율 %.1f%% · '확실' 오경보 %.1f%%" % (
            g, tout, t, r["CarDDval확실오경보"], target, ft, f0, ft - f0, sd, "통과" if ok else "불합격", r["AIHub_B_확실비율"], r["AIHub_B_확실오경보"]))
    else:
        pstar = prec(Yc[g], Sc[g], 0.6)[0]
        cand = np.unique(A[2][g][A[2][g] >= tout])
        t = next((float(c) for c in cand if prec(A[0][g], A[2][g], c)[1] >= 20 and prec(A[0][g], A[2][g], c)[0] >= pstar), None)
        pb, nb = prec(B[0][g], B[2][g], t)
        sd = 2 * np.nanstd([prec(B[0][g][i], B[2][g][i], t)[0] for i in BB])
        ok = pb >= pstar - sd
        r.update(규칙="P*", TH_REVIEW=t if ok else None, Pstar=pstar, val3kB정밀도=pb, 정밀도2σ=sd, 통과=bool(ok),
                 AIHub_B_확실비율=sure(B[0][g], B[2][g], t), S4때_확실비율=PREV[g].get("확실비율"))
        print("%-8s TH_OUT %.3f | P* %.1f → '확실' %.3f: val3kB 정밀도 %.1f ±%.1f (%d장) %s | '확실' 비율 %.1f%% (S4 때 %.1f%%)" % (
            g, tout, pstar, t, pb, sd, nb, "통과" if ok else "불합격", r["AIHub_B_확실비율"], PREV[g].get("확실비율", float("nan"))))
    res[g] = r
json.dump(res, open(os.path.join(RESULTS_EXP, "retune_ens.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
