# -*- coding: utf-8 -*-
"""S1 재현 확인 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt '재현 확인 사전등록'

문턱값은 val3k 에서 정해 고정한 뒤 새 표본 val3kB 를 예측한다. 검사 절반은 안 씀.
출력  results/experiments/aihub_s1_thresholds.json · aihub_s1_replicate.json · 화면 표
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, CACHE, RESULTS, IMAGES  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402
import evalkit as ek  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CAND = {"R0-a": "cardd_v8s_640_s42", "C1": "cardd_s1_c1_last", "C3": "cardd_s1_c3_last"}
E.TAU = 0.05
FULL = os.path.join(DATA, "aihub_full")


def load(sub, w):
    E.LBL = os.path.join(FULL, sub, "labels")
    return E.load_aihub(json.load(open(os.path.join(CACHE, "cache_aihub%s_%s.json" % (sub, w)), encoding="utf-8")))


def cut(imgs, th):
    return [dict(im, preds=[p for p in im["preds"] if p[1] >= th.get(E.GROUP.get(p[0]), 0.25)]) for im in imgs]


# 1) 문턱값 고정 (val3k)
Y, S = {}, {}
for k, w in CAND.items():
    Y, S[k] = K.tables(load("val3k", w))
TH = {"R0-a": {g: 0.25 for g in E.GROUPS}}
for k in ("C1", "C3"):
    TH[k] = {}
    for g in E.GROUPS:
        n = int(((S["R0-a"][g] >= 0.25) & (Y[g] == 0)).sum())
        neg = np.sort(S[k][g][Y[g] == 0])[::-1]
        TH[k][g] = float(max(neg[n], 0.05)) if n < len(neg) else 0.05
json.dump(TH, open(os.path.join(RESULTS, "experiments", "aihub_s1_thresholds.json"), "w"), indent=1)
print("고정 문턱값", {k: {g: round(v, 3) for g, v in t.items()} for k, t in TH.items()}, flush=True)

# 2) 새 표본 val3kB · CarDD val
D = os.path.join(FULL, "val3kB")
paths = sorted(os.path.join(D, "images", f) for f in os.listdir(os.path.join(D, "images")))
val_paths = [os.path.join(IMAGES["val"], f) for f in ek.GT("val").files]
imgs, cardd, S = {}, {}, {}
for k, w in CAND.items():
    P.predict(w, paths, os.path.join(CACHE, "cache_aihubval3kB_%s.json" % w))
    imgs[k] = load("val3kB", w)
    Y, S[k] = K.tables(imgs[k])
    cc = P.predict(w, val_paths, os.path.join(CACHE, "cache_val_single_%s.json" % w))
    cardd[k] = P.cardd_imgs(cc)
    print("읽음", k, flush=True)

N = len(paths); rng = np.random.default_rng(0); BOOT = [rng.integers(0, N, N) for _ in range(500)]
print("\n사진 %d장, 유형이 있는 사진 %%: " % N + "  ".join("%s %.1f" % (g, 100 * Y[g].mean()) for g in E.GROUPS))
res = dict(문턱값=TH, 유형비율={g: 100 * float(Y[g].mean()) for g in E.GROUPS}, 모델={})
rec = lambda y, s, t: 100 * float((s[y == 1] >= t).mean())
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())
for k in CAND:
    print("\n== %s  (문턱값 %s)" % (k, {g: round(TH[k][g], 3) for g in E.GROUPS}))
    print("  묶음      AP (R0-a 대비 ±2σ)       찾기 (R0-a 대비 ±2σ)      오경보% (R0-a 대비 ±2σ)")
    res["모델"][k] = {}
    for g in E.GROUPS:
        y, s, s0, t = Y[g], S[k][g], S["R0-a"][g], TH[k][g]
        d = [(K.ap(y[i], s[i]) - K.ap(y[i], s0[i]), rec(y[i], s[i], t) - rec(y[i], s0[i], .25), fa(y[i], s[i], t) - fa(y[i], s0[i], .25)) for i in BOOT]
        sd = 2 * np.std(np.array(d), axis=0)
        v = (K.ap(y, s), rec(y, s, t), fa(y, s, t)); v0 = (K.ap(y, s0), rec(y, s0, .25), fa(y, s0, .25))
        print("  %-8s %5.1f (%+5.1f ±%3.1f)      %5.1f (%+5.1f ±%3.1f)      %5.1f (%+5.1f ±%3.1f)" % (
            g, v[0], v[0] - v0[0], sd[0], v[1], v[1] - v0[1], sd[1], v[2], v[2] - v0[2], sd[2]))
        res["모델"][k][g] = dict(AP=v[0], AP차=v[0] - v0[0], AP2σ=sd[0], 찾기=v[1], 찾기차=v[1] - v0[1], 찾기2σ=sd[1], 오경보=v[2], 오경보차=v[2] - v0[2], 오경보2σ=sd[2])
    a = E.summarize([E.per_image(im) for im in cut(imgs[k], TH[k])])
    c = E.summarize([E.per_image(im) for im in cut(cardd[k], TH[k])])
    print("  정답 밖 %.2f/장 | IoU0.1 손상 찾기 " % a["정답밖예측_장당"] + " ".join("%s %.1f" % (g, a[g]["손상IoU01"]) for g in E.GROUPS)
          + " | CarDD val 찾기 " + " ".join("%s %.1f" % (g, c[g]["사진유형찾기"]) for g in E.GROUPS) + " | CarDD 정답 밖 %.2f/장" % c["정답밖예측_장당"])
    res["모델"][k]["AI Hub 요약"] = a; res["모델"][k]["CarDD 요약"] = c
for g in E.GROUPS:
    y = Y[g]; d = [K.ap(y[i], S["C3"][g][i]) - K.ap(y[i], S["C1"][g][i]) for i in BOOT]
    print("C3 − C1  %s AP %+.1f ±%.1f" % (g, K.ap(y, S["C3"][g]) - K.ap(y, S["C1"][g]), 2 * np.std(d)))
json.dump(res, open(os.path.join(RESULTS, "experiments", "aihub_s1_replicate.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
