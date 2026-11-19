# -*- coding: utf-8 -*-
"""실사진(AI Hub 검증 6,000장) 수리 판정 평가 — decide() 의 대표 수리 방식이 정답과 맞는지

정답 수리 방식: 사진의 정답 유형 중 작업 규모가 가장 큰 것 (깨짐 > dent > scratch). '이격(Separated)' 정답은 모델이 안 배운 유형이라 빼고,
              빼고 나서 정답이 없는 사진은 평가에서 뺌 (수 보고).
수리 방식 비교는 묶음 단위: 도색(scratch) / 판금+도색(dent) / 교체 계열(crack 교체·용접, glass · lamp · tire 교체).
  AI Hub '파손' 하나가 CarDD 의 crack · glass · lamp 로 나뉘어서, 교체 · 교체·용접 을 같은 것으로 봄.
결과 4가지: 맞게 확정 / 틀리게 확정 / 확인 필요(확정 안 함) / 못 찾음(다시 찍기 안내)
  예전 CarDD 기준의 '틀린 확정' = 틀리게 확정 + 못 찾음 (eval_repair.py 와 같은 정의) 도 같이 냄.
비교: R0-a (처음, 0.25 / 0.6) · S4 단독 (11/8 문턱값) · 지금 웹 S4+s4b (decide.py 문턱값). 사진 단위 짝지은 부트스트랩 2σ.
검사 절반 안 씀. 고르는 실험이 아니라 측정.  사용  python -E -s src/decision/repair_eval_aihub.py
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "analysis"), os.path.join(HERE, "..", "experiments")):
    sys.path.insert(0, p)
from paths import CACHE, DATA, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import decide as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
FULL = os.path.join(DATA, "aihub_full")
KIND = {"도색": "도색", "판금+도색": "판금+도색", "교체·용접": "교체 계열", "교체": "교체 계열"}
GT_KIND = {"scratch": "도색", "dent": "판금+도색", "깨짐": "교체 계열"}
RANK = {"교체 계열": 0, "판금+도색": 1, "도색": 2}


def th(scr, dent, brk, tire=(0.25, 0.6)):
    out = {"scratch": scr, "dent": dent, "crack": brk, "glass shatter": brk, "lamp broken": brk, "tire flat": tire}
    return {k: v[0] for k, v in out.items()}, {k: v[1] for k, v in out.items()}


CONFIGS = {
    "R0-a (처음)": ("cache_aihub%s_cardd_v8s_640_s42.json", th((0.25, 0.6), (0.25, 0.6), (0.25, 0.6))),
    "S4 단독": ("cache_aihub%s_cardd_s4_last.json", th((0.180, 0.394), (0.073, 0.423), (0.05, 0.656))),
    "지금 웹 S4+s4b": ("cache_aihub%s_ens_S4s4b.json", (dict(D.TH_OUT), dict(D.TH_REVIEW))),
}


def rows_for(name):
    pat, (tout, trev) = CONFIGS[name]
    D.TH_OUT, D.TH_AREA, D.TH_REVIEW = dict(tout), dict(tout), dict(trev)
    out, n_sep_only, n_sep = {}, 0, 0
    for sub in ("val3k", "val3kB"):
        E.LBL = os.path.join(FULL, sub, "labels")
        for im in E.load_aihub(json.load(open(os.path.join(CACHE, pat % sub)))):
            kinds = {g for g, _ in im["gts"]}
            n_sep += "이격" in kinds
            gk = {GT_KIND[g] for g in kinds if g in GT_KIND}
            if not gk:
                n_sep_only += 1; continue
            g_rep = min(gk, key=RANK.get)
            H, W = im["gts"][0][1]["size"]
            d = D.decide([{"cls": c, "conf": s, "mask": r} for c, s, r in im["preds"]], W, H)["decision"]
            p_rep = KIND.get(d["repair"]) if d["repair"] else None
            res = "못 찾음" if p_rep is None else ("확인 필요" if not d["confirmed"] else ("맞게 확정" if p_rep == g_rep else "틀리게 확정"))
            out[(sub, im["fn"])] = (res, p_rep == g_rep, g_rep, p_rep)
    return out, n_sep_only, n_sep


CATS = ["맞게 확정", "틀리게 확정", "확인 필요", "못 찾음"]


def stats(rows, keys):
    r = [rows[k] for k in keys]; n = len(r)
    s = {c: 100 * sum(x[0] == c for x in r) / n for c in CATS}
    s["예전 정의 틀린 확정"] = s["틀리게 확정"] + s["못 찾음"]
    s["검토 무시 오판"] = 100 * sum(not x[1] for x in r) / n
    conf = [x for x in r if x[0] in ("맞게 확정", "틀리게 확정")]
    s["확정한 것 중 맞은 비율"] = 100 * sum(x[0] == "맞게 확정" for x in conf) / max(len(conf), 1)
    return s


R = {}
for name in CONFIGS:
    R[name], n_sep_only, n_sep = rows_for(name)
    print("읽음", name, len(R[name]), "장 (이격만 있어 뺀 사진 %d, 이격이 섞인 사진 %d)" % (n_sep_only, n_sep), flush=True)
keys = sorted(set.intersection(*[set(r) for r in R.values()]))
rng = np.random.default_rng(0); BS = [rng.integers(0, len(keys), len(keys)) for _ in range(500)]
MET = CATS + ["예전 정의 틀린 확정", "검토 무시 오판", "확정한 것 중 맞은 비율"]
res = {"사진수": len(keys)}
print("\nAI Hub 검증 %d장, 사진 단위 (차 = 지금 웹 − R0-a, ±2σ)" % len(keys))
print("%-16s" % "" + "".join("%14s" % m[:10] for m in MET))
base = {}
for name in CONFIGS:
    s = stats(R[name], keys); res[name] = s
    print("%-16s" % name + "".join("%14.1f" % s[m] for m in MET))
for a, b in (("지금 웹 S4+s4b", "R0-a (처음)"), ("지금 웹 S4+s4b", "S4 단독")):
    bs = []
    for idx in BS:
        kk = [keys[i] for i in idx]; sa, sb = stats(R[a], kk), stats(R[b], kk)
        bs.append([sa[m] - sb[m] for m in MET])
    d0 = [res[a][m] - res[b][m] for m in MET]; sd = 2 * np.std(np.array(bs), axis=0)
    res["차 %s − %s" % (a, b)] = {m: (d0[i], sd[i]) for i, m in enumerate(MET)}
    print("%-16s" % ("차 vs " + b[:6]) + "".join("%9.1f±%-4.1f" % (d0[i], sd[i]) for i in range(len(MET))))
# 정답 수리 방식별 (지금 웹)
print("\n지금 웹, 정답 수리 방식별")
for g in ("도색", "판금+도색", "교체 계열"):
    kk = [k for k in keys if R["지금 웹 S4+s4b"][k][2] == g]
    s = stats(R["지금 웹 S4+s4b"], kk); res.setdefault("정답별", {})[g] = dict(s, n=len(kk))
    wrong = [R["지금 웹 S4+s4b"][k][3] for k in kk if R["지금 웹 S4+s4b"][k][0] == "틀리게 확정"]
    print("  %-8s %5d장 | 맞게 확정 %.1f · 틀리게 확정 %.1f · 확인 필요 %.1f · 못 찾음 %.1f | 틀리게 확정한 것: %s" % (
        g, len(kk), s["맞게 확정"], s["틀리게 확정"], s["확인 필요"], s["못 찾음"], {w: wrong.count(w) for w in set(wrong)}))
json.dump(res, open(os.path.join(RESULTS_EXP, "repair_eval_aihub.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
