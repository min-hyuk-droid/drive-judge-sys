# -*- coding: utf-8 -*-
"""근접 사진 오경보 — 사전등록 docs/analysis/근접사진_오경보_사전등록.txt

A1: 묶음마다 t = max(tA, tC)
    tA = AI Hub val3k 에서 S4 오경보를 R0-a(0.25) 와 같게 맞춘 값
    tC = CarDD val 에서 S4 오경보를 R0-a(0.25) 와 같게 맞춘 값
A2 (상한): 근접 여부를 안다면 AI Hub 는 tA, CarDD 는 tC.
확인: AI Hub val3kB. 캐시만 씀.
사용 python -I src/analysis/closeup_fa.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from paths import CACHE, DATA, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
W = {"R0-a": "cardd_v8s_640_s42", "S4": "cardd_s4_last"}


def aihub(sub, w):
    E.LBL = os.path.join(DATA, "aihub_full", sub, "labels")
    return K.tables(E.load_aihub(json.load(open(os.path.join(CACHE, "cache_aihub%s_%s.json" % (sub, w))))))


def match(y, s, s0):
    n = int(((s0 >= 0.25) & (y == 0)).sum())
    neg = np.sort(s[y == 0])[::-1]
    return float(max(neg[n], 0.05)) if n < len(neg) else 0.05


rec = lambda y, s, t: 100 * float((s[y == 1] >= t).mean())
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())
T = {}
for k, w in W.items():
    T[k] = dict(A=aihub("val3k", w), B=aihub("val3kB", w), C=K.tables(P.cardd_imgs(json.load(open(os.path.join(CACHE, "cache_val_single_%s.json" % w))))))
rng = np.random.default_rng(0)
BB = [rng.integers(0, 3000, 3000) for _ in range(500)]
BC = [rng.integers(0, 810, 810) for _ in range(500)]


def diff2s(y, s1, t1, s0, t0, idx):
    d = np.array([(rec(y[i], s1[i], t1) - rec(y[i], s0[i], t0), fa(y[i], s1[i], t1) - fa(y[i], s0[i], t0)) for i in idx])
    return 2 * d.std(axis=0)


res = {}
print("묶음     tA(AI Hub) tC(CarDD)  t=max | AI Hub val3kB 찾기 / 오경보: tA → t (찾기 차 ±2σ) | CarDD val 찾기 / 오경보: R0-a 0.25 · S4 tA · S4 t (오경보 차 vs R0-a ±2σ)")
for g in E.GROUPS:
    (YA, SA), (YB, SB), (YC, SC) = [(T["S4"][x][0][g], T["S4"][x][1][g]) for x in "ABC"]
    SA0, SB0, SC0 = [T["R0-a"][x][1][g] for x in "ABC"]
    tA, tC = match(YA, SA, SA0), match(YC, SC, SC0)
    t = max(tA, tC)
    dB = diff2s(YB, SB, t, SB, tA, BB)
    dC = diff2s(YC, SC, t, SC0, 0.25, BC)
    r = dict(tA=tA, tC=tC, t=t,
             AIHub_B=dict(찾기_tA=rec(YB, SB, tA), 오경보_tA=fa(YB, SB, tA), 찾기_t=rec(YB, SB, t), 오경보_t=fa(YB, SB, t), 찾기차2σ=dB[0],
                          R0a찾기=rec(YB, SB0, .25), R0a오경보=fa(YB, SB0, .25)),
             CarDD=dict(R0a찾기=rec(YC, SC0, .25), R0a오경보=fa(YC, SC0, .25), 찾기_tA=rec(YC, SC, tA), 오경보_tA=fa(YC, SC, tA),
                        찾기_t=rec(YC, SC, t), 오경보_t=fa(YC, SC, t), 오경보차2σ=dC[1], 찾기차2σ=dC[0]))
    res[g] = r
    a, c = r["AIHub_B"], r["CarDD"]
    print("%-8s %.3f     %.3f     %.3f | %5.1f/%4.1f → %5.1f/%4.1f (%+5.1f ±%.1f)        | %5.1f/%4.1f · %5.1f/%4.1f · %5.1f/%4.1f (%+5.1f ±%.1f)" % (
        g, tA, tC, t, a["찾기_tA"], a["오경보_tA"], a["찾기_t"], a["오경보_t"], a["찾기_t"] - a["찾기_tA"], dB[0],
        c["R0a찾기"], c["R0a오경보"], c["찾기_tA"], c["오경보_tA"], c["찾기_t"], c["오경보_t"], c["오경보_t"] - c["R0a오경보"], dC[1]))
print("\nA2 상한 (근접 여부를 완벽히 안다면): AI Hub 는 tA 그대로, CarDD 는 tC")
for g in E.GROUPS:
    YC, SC = T["S4"]["C"][0][g], T["S4"]["C"][1][g]
    print("  %-8s CarDD 찾기 %.1f (R0-a %.1f) · 오경보 %.1f (R0-a %.1f)" % (g, rec(YC, SC, res[g]["tC"]), res[g]["CarDD"]["R0a찾기"], fa(YC, SC, res[g]["tC"]), res[g]["CarDD"]["R0a오경보"]))
    res[g]["A2_CarDD"] = dict(찾기=rec(YC, SC, res[g]["tC"]), 오경보=fa(YC, SC, res[g]["tC"]))
json.dump(res, open(os.path.join(RESULTS_EXP, "closeup_fa.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
