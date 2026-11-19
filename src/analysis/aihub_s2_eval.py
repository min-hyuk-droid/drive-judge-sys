# -*- coding: utf-8 -*-
"""본 학습 S2 · S3 · S4 평가 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt 'S2 사전등록' · 'S3 사전등록' · 'S4 사전등록'

AP = val3k + val3kB 6,000장. 문턱값 = val3k 에서 R0-a(0.25) 와 오경보 장 수를 맞춰 고정, 찾기 · 오경보 = val3kB. 검사 절반은 안 씀.
시드 노이즈 = S2 와 S2-s7 의 차이.
출력  results/experiments/aihub_s2_eval.json · 화면 표
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, CACHE, RESULTS, IMAGES, MODELS  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402
import evalkit as ek  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CAND = {"R0-a": "cardd_v8s_640_s42", "C3": "cardd_s1_c3_last", "S2": "cardd_s2_last", "S2-s7": "cardd_s2_s7_last", "S3": "cardd_s3_last", "S4": "cardd_s4_last"}
E.TAU = 0.05
FULL = os.path.join(DATA, "aihub_full")
val_paths = [os.path.join(IMAGES["val"], f) for f in ek.GT("val").files]


def load(sub, w):
    D = os.path.join(FULL, sub)
    paths = sorted(os.path.join(D, "images", f) for f in os.listdir(os.path.join(D, "images")))
    ca = P.predict(w, paths, os.path.join(CACHE, "cache_aihub%s_%s.json" % (sub, w)))
    E.LBL = os.path.join(D, "labels")
    return E.load_aihub(ca)


def cut(imgs, th):
    return [dict(im, preds=[p for p in im["preds"] if p[1] >= th.get(E.GROUP.get(p[0]), 0.25)]) for im in imgs]


rec = lambda y, s, t: 100 * float((s[y == 1] >= t).mean())
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())
A, B, cardd, YA, YB, SA, SB = {}, {}, {}, None, None, {}, {}
for k, w in CAND.items():
    if not os.path.exists(os.path.join(MODELS, w + ".pt")):
        print("없음 — 건너뜀:", k, w); continue
    A[k], B[k] = load("val3k", w), load("val3kB", w)
    YA, SA[k] = K.tables(A[k]); YB, SB[k] = K.tables(B[k])
    cardd[k] = P.cardd_imgs(P.predict(w, val_paths, os.path.join(CACHE, "cache_val_single_%s.json" % w)))
    print("읽음", k, flush=True)

TH = {"R0-a": {g: 0.25 for g in E.GROUPS}}
for k in SA:
    if k == "R0-a":
        continue
    TH[k] = {}
    for g in E.GROUPS:
        n = int(((SA["R0-a"][g] >= 0.25) & (YA[g] == 0)).sum())
        neg = np.sort(SA[k][g][YA[g] == 0])[::-1]
        TH[k][g] = float(max(neg[n], 0.05)) if n < len(neg) else 0.05

Y6 = {g: np.r_[YA[g], YB[g]] for g in E.GROUPS}
S6 = {k: {g: np.r_[SA[k][g], SB[k][g]] for g in E.GROUPS} for k in SA}
REF = "S3" if "S4" in S6 else "S2" if "S3" in S6 else "C3"
rng = np.random.default_rng(0)
B6 = [rng.integers(0, 6000, 6000) for _ in range(500)]
BB = [rng.integers(0, 3000, 3000) for _ in range(500)]
res = dict(문턱값=TH, 모델={})
for k in SA:
    print("\n== %s  (문턱값 %s)" % (k, {g: round(TH[k][g], 3) for g in E.GROUPS}))
    print("  묶음      AP 6,000장   R0-a 대비 ±2σ    %s 대비 ±2σ      | val3kB 찾기 (R0-a 대비 ±2σ)   오경보%% (R0-a 대비 ±2σ)" % REF)
    res["모델"][k] = {}
    for g in E.GROUPS:
        y, s = Y6[g], S6[k][g]; a = K.ap(y, s)
        d0 = 2 * np.std([K.ap(y[i], s[i]) - K.ap(y[i], S6["R0-a"][g][i]) for i in B6])
        ref = S6[REF][g]
        d3 = 2 * np.std([K.ap(y[i], s[i]) - K.ap(y[i], ref[i]) for i in B6])
        yb, sb, s0, t = YB[g], SB[k][g], SB["R0-a"][g], TH[k][g]
        dd = 2 * np.std(np.array([(rec(yb[i], sb[i], t) - rec(yb[i], s0[i], .25), fa(yb[i], sb[i], t) - fa(yb[i], s0[i], .25)) for i in BB]), axis=0)
        print("  %-8s %5.1f     %+5.1f ±%3.1f     %+5.1f ±%3.1f     | %5.1f (%+5.1f ±%3.1f)         %5.1f (%+5.1f ±%3.1f)" % (
            g, a, a - K.ap(y, S6["R0-a"][g]), d0, a - K.ap(y, ref), d3, rec(yb, sb, t), rec(yb, sb, t) - rec(yb, s0, .25), dd[0],
            fa(yb, sb, t), fa(yb, sb, t) - fa(yb, s0, .25), dd[1]))
        res["모델"][k][g] = dict(AP=a, AP차_R0a=a - K.ap(y, S6["R0-a"][g]), AP2σ_R0a=d0, AP차_기준=a - K.ap(y, ref), AP2σ_기준=d3,
                                찾기=rec(yb, sb, t), 찾기차=rec(yb, sb, t) - rec(yb, s0, .25), 찾기2σ=dd[0], 오경보=fa(yb, sb, t), 오경보차=fa(yb, sb, t) - fa(yb, s0, .25), 오경보2σ=dd[1])
    a = E.summarize([E.per_image(im) for im in cut(B[k], TH[k])])
    c = E.summarize([E.per_image(im) for im in cut(cardd[k], TH[k])])
    print("  정답 밖 %.2f/장 | IoU0.1 손상 찾기 " % a["정답밖예측_장당"] + " ".join("%s %.1f" % (g, a[g]["손상IoU01"]) for g in E.GROUPS)
          + " | CarDD val 찾기 " + " ".join("%s %.1f" % (g, c[g]["사진유형찾기"]) for g in E.GROUPS) + " | CarDD 정답 밖 %.2f/장" % c["정답밖예측_장당"])
    res["모델"][k]["AI Hub 요약"] = a; res["모델"][k]["CarDD 요약"] = c
if "S2" in S6 and "S2-s7" in S6:
    noise = {g: round(abs(K.ap(Y6[g], S6["S2"][g]) - K.ap(Y6[g], S6["S2-s7"][g])), 1) for g in E.GROUPS}
    print("\n시드 노이즈 AP (S2 vs S2-s7):", noise)
    res["시드노이즈"] = noise
json.dump(res, open(os.path.join(RESULTS, "experiments", "aihub_s2_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
