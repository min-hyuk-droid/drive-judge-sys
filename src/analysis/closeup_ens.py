# -*- coding: utf-8 -*-
"""근접 사진 오경보 B2-가벼운 판 — S4 + R0-a 를 E2 규칙으로 합침 (사전등록 docs/analysis/근접사진_오경보_사전등록.txt).
캐시만 씀. 사용 python -I src/analysis/closeup_ens.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "experiments"), os.path.join(HERE, "..", "decision")):
    sys.path.insert(0, p)
from paths import CACHE, DATA, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402
import run_photo as rp  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
W0, W4 = "cardd_v8s_640_s42", "cardd_s4_last"
FILES = {"A": "cache_aihubval3k_%s.json", "B": "cache_aihubval3kB_%s.json", "C": "cache_val_single_%s.json"}


def merged(key):
    a = json.load(open(os.path.join(CACHE, FILES[key] % W4))); b = json.load(open(os.path.join(CACHE, FILES[key] % W0)))
    return {fn: [p for p in rp.ensemble([a.get(fn, []), b.get(fn, [])]) if p[1] >= 0.05] for fn in a}, a, b


def imgs(key, cache):
    if key == "C":
        return P.cardd_imgs(cache)
    E.LBL = os.path.join(DATA, "aihub_full", "val3k" if key == "A" else "val3kB", "labels")
    return E.load_aihub(cache)


T = {}
for key in "ABC":
    m, a, b = merged(key)
    T[key] = {name: K.tables(imgs(key, c)) for name, c in (("S4+R0a", m), ("S4", a), ("R0-a", b))}
rec = lambda y, s, t: 100 * float((s[y == 1] >= t).mean())
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())


def match(y, s, s0):
    n = int(((s0 >= 0.25) & (y == 0)).sum()); neg = np.sort(s[y == 0])[::-1]
    return float(max(neg[n], 0.05)) if n < len(neg) else 0.05


rng = np.random.default_rng(0)
BB = [rng.integers(0, 3000, 3000) for _ in range(500)]
res = {}
print("묶음     모델     문턱값 | AP AI Hub 6,000 · CarDD val | val3kB 찾기 / 오경보 (S4 대비 찾기 ±2σ) | CarDD val 찾기 / 오경보")
for g in E.GROUPS:
    Y = {k: T[k]["S4"][0][g] for k in "ABC"}
    S0 = {k: T[k]["R0-a"][1][g] for k in "ABC"}
    tS4 = match(Y["A"], T["A"]["S4"][1][g], S0["A"])
    for name in ("R0-a", "S4", "S4+R0a"):
        S = {k: T[k][name][1][g] for k in "ABC"}
        t = 0.25 if name == "R0-a" else match(Y["A"], S["A"], S0["A"])
        ap6 = K.ap(np.r_[Y["A"], Y["B"]], np.r_[S["A"], S["B"]]); apc = K.ap(Y["C"], S["C"])
        sB4 = T["B"]["S4"][1][g]
        d = 2 * np.std([rec(Y["B"][i], S["B"][i], t) - rec(Y["B"][i], sB4[i], tS4) for i in BB])
        print("%-8s %-8s %.3f | %5.1f · %5.1f | %5.1f / %4.1f (%+5.1f ±%.1f) | %5.1f / %4.1f" % (
            g, name, t, ap6, apc, rec(Y["B"], S["B"], t), fa(Y["B"], S["B"], t), rec(Y["B"], S["B"], t) - rec(Y["B"], sB4, tS4), d,
            rec(Y["C"], S["C"], t), fa(Y["C"], S["C"], t)))
        res.setdefault(g, {})[name] = dict(문턱값=t, AP6000=ap6, AP_CarDD=apc, val3kB찾기=rec(Y["B"], S["B"], t), val3kB오경보=fa(Y["B"], S["B"], t),
                                         찾기차_S4=rec(Y["B"], S["B"], t) - rec(Y["B"], sB4, tS4), 찾기차2σ=d,
                                         CarDD찾기=rec(Y["C"], S["C"], t), CarDD오경보=fa(Y["C"], S["C"], t))
json.dump(res, open(os.path.join(RESULTS_EXP, "closeup_ens.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
