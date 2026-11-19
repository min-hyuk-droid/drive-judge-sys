# -*- coding: utf-8 -*-
"""판정 모듈 문턱값 S4 재조정 — 사전등록 docs/analysis/판정문턱값_S4_재조정_사전등록.txt

TAU_REVIEW('확실') 를 E2 의 CarDD val 0.6 과 같은 사진 단위 정밀도가 되도록 S4 · AI Hub val3k 에서 고르고 val3kB 에서 확인.
캐시만 씀 (검사 절반 안 씀). 출력 results/experiments/retune_s4.json
사용  python -I src/decision/retune_s4.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis")); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from paths import CACHE, DATA, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
OUT_TH = json.load(open(os.path.join(RESULTS_EXP, "aihub_test_th.json"), encoding="utf-8"))
MIN_N = 20


def aihub(sub):
    E.LBL = os.path.join(DATA, "aihub_full", sub, "labels")
    return K.tables(E.load_aihub(json.load(open(os.path.join(CACHE, "cache_aihub%s_cardd_s4_last.json" % sub)))))


def prec(y, s, t):
    k = s >= t
    return 100 * float(y[k].mean()) if k.sum() else float("nan"), int(k.sum())


Yc, Sc = K.tables(E.load_cardd("val"))       # E2+M1-b (cache_val_ens_E2_m1b)
YA, SA = aihub("val3k"); YB, SB = aihub("val3kB")
rng = np.random.default_rng(0); BB = [rng.integers(0, len(YB["dent"]), len(YB["dent"])) for _ in range(500)]
res = {}
print("묶음     P*(E2·CarDD val ≥0.6)   S4 고른 문턱값   val3k 정밀도   val3kB 정밀도 ±2σ   판정   '확실' 비율(val3kB, 유형 있는 사진)")
for g in E.GROUPS:
    pstar, nc = prec(Yc[g], Sc[g], 0.6)
    lo = OUT_TH[g]
    cand = np.unique(SA[g][SA[g] >= lo])
    t = next((float(c) for c in cand if prec(YA[g], SA[g], c)[1] >= MIN_N and prec(YA[g], SA[g], c)[0] >= pstar), None)
    if t is None:
        print("%-8s %5.1f (%d장)   정밀도 목표에 못 미침 → 0.6 유지" % (g, pstar, nc)); res[g] = dict(Pstar=pstar, 문턱값=0.6, 통과=False); continue
    pa, na = prec(YA[g], SA[g], t); pb, nb = prec(YB[g], SB[g], t)
    sd = 2 * np.nanstd([prec(YB[g][i], SB[g][i], t)[0] for i in BB])
    ok = pb >= pstar - sd
    sure = 100 * float((SB[g][YB[g] == 1] >= t).mean())
    print("%-8s %5.1f (%d장)            %.3f          %5.1f (%d장)   %5.1f ±%.1f (%d장)   %s   %.1f%%" % (
        g, pstar, nc, t, pa, na, pb, sd, nb, "통과" if ok else "불합격→0.6", sure))
    res[g] = dict(Pstar=pstar, 문턱값=t if ok else 0.6, 고른값=t, val3k정밀도=pa, val3kB정밀도=pb, 정밀도2σ=sd, 통과=bool(ok), 확실비율=sure)
json.dump(res, open(os.path.join(RESULTS_EXP, "retune_s4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
