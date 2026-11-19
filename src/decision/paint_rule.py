# -*- coding: utf-8 -*-
"""'긁힘만 확실' 도색 확정 규칙 — 사전등록 docs/analysis/도색확정_규칙_사전등록.txt

지금 웹(S4+s4b, decide.py 문턱값)의 판정을 사진마다 한 번 내고, 대표가 scratch 인 사진만 확정 여부를 t_paint 로 다시 매김.
R1 = 대표 scratch 면 확정 안 함, R3 = val3k 에서 도색 확정 정밀도 ≥ P_target 인 가장 낮은 t_paint → val3kB 확인.
사용  python -E -s src/decision/paint_rule.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "analysis"), os.path.join(HERE, "..", "experiments")):
    sys.path.insert(0, p)
from paths import CACHE, DATA, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import decide as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
FULL = os.path.join(DATA, "aihub_full")
KIND = {"도색": "도색", "판금+도색": "판금+도색", "교체·용접": "교체 계열", "교체": "교체 계열"}
GT_KIND = {"scratch": "도색", "dent": "판금+도색", "깨짐": "교체 계열", "tire": "교체 계열"}
RANK = {"교체 계열": 0, "판금+도색": 1, "도색": 2}


def rows(imgs):
    """사진마다 (정답 대표, 예측 대표, 확정 여부, 대표 유형, 대표 유형 최고 신뢰도)."""
    out = []
    for im in imgs:
        gk = {GT_KIND[g] for g, _ in im["gts"] if g in GT_KIND}
        if not gk:
            continue
        H, W = im["gts"][0][1]["size"]
        r = D.decide([{"cls": c, "conf": s, "mask": m} for c, s, m in im["preds"]], W, H)
        d = r["decision"]
        sev = d["decided_by"]
        out.append((min(gk, key=RANK.get), KIND.get(d["repair"]) if d["repair"] else None, d["confirmed"], sev,
                    r["by_type"][sev]["max_conf"] if sev else 0.0))
    return out


def outcome(r, t_paint):
    """규칙 적용 후 결과: 맞게 확정 / 틀리게 확정 / 확인 필요 / 못 찾음."""
    g, p, ok, sev, mc = r
    if p is None:
        return "못 찾음"
    if sev == "scratch":
        ok = ok and mc >= t_paint
    return "확인 필요" if not ok else ("맞게 확정" if p == g else "틀리게 확정")


CATS = ["맞게 확정", "틀리게 확정", "확인 필요", "못 찾음"]


def summ(R, t):
    o = [outcome(r, t) for r in R]; n = len(o)
    s = {c: 100 * o.count(c) / n for c in CATS}
    paint = [outcome(r, t) for r in R if r[3] == "scratch" and r[1] is not None]
    pc = [x for x in paint if x in ("맞게 확정", "틀리게 확정")]
    s["도색 확정 정밀도"] = 100 * pc.count("맞게 확정") / max(len(pc), 1); s["도색 확정 수"] = len(pc)
    allc = [x for x in o if x in ("맞게 확정", "틀리게 확정")]
    s["확정 정밀도(전체)"] = 100 * allc.count("맞게 확정") / max(len(allc), 1)
    return s


def aihub(sub):
    E.LBL = os.path.join(FULL, sub, "labels")
    return rows(E.load_aihub(json.load(open(os.path.join(CACHE, "cache_aihub%s_ens_S4s4b.json" % sub)))))


A, B = aihub("val3k"), aihub("val3kB")
C = rows([dict(im, gts=[(g, r) for g, r in im["gts"]]) for im in P.cardd_imgs(json.load(open(os.path.join(CACHE, "cache_val_ens_S4s4b_m1b.json"))))])
T0 = D.TH_REVIEW["scratch"]

# P_target = val3k 에서 대표가 dent 또는 깨짐인 확정의 정밀도
oth = [r for r in A if r[3] not in (None, "scratch") and r[2]]
P_target = 100 * np.mean([r[0] == r[1] for r in oth])
cands = sorted({r[4] for r in A if r[3] == "scratch" and r[4] >= T0})
t3 = next((t for t in cands if summ(A, t)["도색 확정 수"] >= 20 and summ(A, t)["도색 확정 정밀도"] >= P_target), None)
print("P_target (val3k, 대표 dent·깨짐 확정의 정밀도) = %.1f%%  (%d장)   지금 scratch 확실 %.3f → R3 t_paint = %s" % (
    P_target, len(oth), T0, "%.3f" % t3 if t3 else "목표 못 맞춤"))

rng = np.random.default_rng(0); BS = [rng.integers(0, len(B), len(B)) for _ in range(500)]
res = dict(P_target=P_target, t_paint=t3, 기존=T0)
for setname, R in (("val3k (고른 곳)", A), ("val3kB (확인)", B), ("CarDD val (참고)", C)):
    print("\n== %s  %d장" % (setname, len(R)))
    print("  %-14s %8s %9s %8s %7s | %12s %8s | %12s" % ("", "맞게 확정", "틀리게 확정", "확인 필요", "못 찾음", "도색 확정 정밀도", "도색 확정 수", "확정 정밀도 전체"))
    for nm, t in (("지금", T0), ("R3 t=%.3f" % (t3 or 0), t3 or T0), ("R1 (안 함)", 9.9)):
        s = summ(R, t); res.setdefault(setname, {})[nm] = s
        print("  %-14s %8.1f %9.1f %8.1f %7.1f | %12.1f %8d | %12.1f" % (nm, s["맞게 확정"], s["틀리게 확정"], s["확인 필요"], s["못 찾음"],
                                                                     s["도색 확정 정밀도"], s["도색 확정 수"], s["확정 정밀도(전체)"]))
    if R is B and t3:
        d = np.array([[summ([B[i] for i in idx], t3)[m] - summ([B[i] for i in idx], T0)[m] for m in ("틀리게 확정", "맞게 확정")] for idx in BS])
        p = np.array([summ([B[i] for i in idx], t3)["도색 확정 정밀도"] for idx in BS])
        s3, s0 = summ(B, t3), summ(B, T0)
        dd = dict(틀리게확정차=s3["틀리게 확정"] - s0["틀리게 확정"], 틀리게2σ=2 * d[:, 0].std(), 맞게확정차=s3["맞게 확정"] - s0["맞게 확정"], 맞게2σ=2 * d[:, 1].std(),
                  도색정밀도=s3["도색 확정 정밀도"], 도색정밀도2σ=2 * p.std())
        ok = dd["도색정밀도"] >= P_target - dd["도색정밀도2σ"] and -dd["틀리게확정차"] > dd["틀리게2σ"]
        dd["채택"] = bool(ok); res["판정"] = dd
        print("  R3 − 지금: 틀리게 확정 %+.1f ±%.1f · 맞게 확정 %+.1f ±%.1f · 도색 확정 정밀도 %.1f ±%.1f (목표 %.1f) → %s" % (
            dd["틀리게확정차"], dd["틀리게2σ"], dd["맞게확정차"], dd["맞게2σ"], dd["도색정밀도"], dd["도색정밀도2σ"], P_target, "채택" if ok else "불합격"))
json.dump(res, open(os.path.join(RESULTS_EXP, "paint_rule.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
