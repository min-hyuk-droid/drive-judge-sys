# -*- coding: utf-8 -*-
"""S1 '효과 없음' 후속 — 작업 규칙 3 층위 상한 계산 (사후 분석, 사전등록 판정을 바꾸지 않음)

대표 표본 3,000장(검증 절반)에서 신뢰도 문턱값을 움직여 본다. 캐시(신뢰도 0.05 이상)만 쓰고 검사 절반은 안 씀.
  AP          문턱값과 무관한 사진 단위 유형 찾기 (사진을 묶음별 최고 신뢰도로 줄 세움)
  같은 오경보  그 유형이 없는 사진에 그 유형을 낸 장 수를 R0-a(0.25) 와 맞췄을 때 찾기
  0.05 찾기   이 모델이 낼 수 있는 찾기의 끝 (문턱값 층위의 상한)
  자리 혼동   정답 손상 자리(IoU 0.1 이상)에 무엇을 냈나 → 위치는 맞고 유형만 틀린 몫
출력  results/experiments/aihub_s1_ceiling.json · 화면 표
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, CACHE, RESULTS  # noqa: E402
import aihub_eval as E  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CAND = {"R0-a": "cardd_v8s_640_s42", "P-A": "cardd_aihub_pilot_last", "C1": "cardd_s1_c1_last", "C1-s7": "cardd_s1_c1_s7_last",
        "C2": "cardd_s1_c2_last", "C3": "cardd_s1_c3_last"}
E.LBL = os.path.join(DATA, "aihub_full", "val3k", "labels")
E.TAU = 0.05


def ap(y, s):
    o = np.argsort(-s, kind="stable"); y = y[o]
    if not y.sum():
        return 0.0
    return float((np.cumsum(y)[y > 0] / (np.nonzero(y)[0] + 1)).mean()) * 100


def at_same_alarm(y, s, s0):
    """R0-a 0.25 와 오경보 장 수를 맞췄을 때의 찾기(%)."""
    k = int(((s0 >= 0.25) & (y == 0)).sum())
    neg = np.sort(s[y == 0])[::-1]
    t = max(neg[k] if k < len(neg) else 0.0, 1e-9)
    return float((s[y == 1] > t).mean()) * 100


def tables(imgs):
    Y = {g: np.array([any(x == g for x, _ in im["gts"]) for im in imgs], int) for g in E.GROUPS}
    S = {g: np.array([max([c for k, c, _ in im["preds"] if E.GROUP.get(k) == g] or [0.0]) for im in imgs]) for g in E.GROUPS}
    return Y, S


def confusion(imgs, tau):
    """정답 손상 자리에 낸 것: 같은 유형 / 다른 유형 / 없음 (손상 % ), 다른 유형이면 무엇인지."""
    out = {g: dict(같은=0, 없음=0, 수=0, 다른={}) for g in E.GROUPS}
    for im in imgs:
        P = [(E.GROUP.get(k, "tire"), r) for k, c, r in im["preds"] if c >= tau]
        for g, r in im["gts"]:
            if g not in out:
                continue
            o = out[g]; o["수"] += 1
            iou = np.array(mu.iou([r], [p[1] for p in P], [0] * len(P))).reshape(-1) if P else np.zeros(0)
            hit = [P[i][0] for i in np.nonzero(iou >= 0.1)[0]]
            if g in hit:
                o["같은"] += 1
            elif hit:
                b = P[int(iou.argmax())][0]; o["다른"][b] = o["다른"].get(b, 0) + 1
            else:
                o["없음"] += 1
    return out


if __name__ == "__main__":
    Y, S, conf = None, {}, {}
    for k, w in CAND.items():
        imgs = E.load_aihub(json.load(open(os.path.join(CACHE, "cache_aihubval3k_%s.json" % w), encoding="utf-8")))
        y, S[k] = tables(imgs)
        assert Y is None or all((Y[g] == y[g]).all() for g in E.GROUPS)
        Y = y
        conf[k] = {t: confusion(imgs, t) for t in (0.25, 0.05)}
        print("읽음", k, flush=True)

    N = len(next(iter(Y.values())))
    print("\n사진 %d장, 유형이 있는 사진 %%: " % N + "  ".join("%s %.1f" % (g, 100 * Y[g].mean()) for g in E.GROUPS) + "  (AP 의 찍기 수준)")
    res = dict(사진=N, 유형비율={g: 100 * float(Y[g].mean()) for g in E.GROUPS}, 모델={})
    rng = np.random.default_rng(0); BOOT = [rng.integers(0, N, N) for _ in range(500)]
    for k in CAND:
        res["모델"][k] = {}
        print("\n== %s" % k)
        print("  묶음      찾기0.25 오경보률0.25 정밀0.25 | 찾기0.05 정밀0.05 | AP (R0-a 대비 ±2σ)        | 같은 오경보 찾기 (R0-a 대비 ±2σ)")
        for g in E.GROUPS:
            y, s, s0 = Y[g], S[k][g], S["R0-a"][g]
            rec = lambda t: 100 * float((s[y == 1] >= t).mean())
            fa = lambda t: 100 * float((s[y == 0] >= t).mean())
            pr = lambda t: 100 * float(y[s >= t].mean()) if (s >= t).any() else 0.0
            a, sa = ap(y, s), at_same_alarm(y, s, s0)
            da = [ap(y[i], s[i]) - ap(y[i], s0[i]) for i in BOOT]
            ds = [at_same_alarm(y[i], s[i], s0[i]) - at_same_alarm(y[i], s0[i], s0[i]) for i in BOOT]
            a0, sa0 = ap(y, s0), at_same_alarm(y, s0, s0)
            print("  %-8s %6.1f  %8.1f  %8.1f | %7.1f %7.1f | %5.1f (%+5.1f ±%3.1f)         | %5.1f (%+5.1f ±%3.1f)" % (
                g, rec(.25), fa(.25), pr(.25), rec(.05), pr(.05), a, a - a0, 2 * np.std(da), sa, sa - sa0, 2 * np.std(ds)))
            res["모델"][k][g] = dict(찾기025=rec(.25), 오경보률025=fa(.25), 정밀025=pr(.25), 찾기005=rec(.05), 정밀005=pr(.05), AP=a, AP차=a - a0,
                                   AP차2σ=2 * float(np.std(da)), 같은오경보찾기=sa, 같은오경보차=sa - sa0, 같은오경보차2σ=2 * float(np.std(ds)))
        for t in (0.25, 0.05):
            line = []
            for g in E.GROUPS:
                c = conf[k][t][g]; n = c["수"]
                line.append("%s 같은 %.0f 다른 %.0f %s 없음 %.0f" % (g, 100 * c["같은"] / n, 100 * sum(c["다른"].values()) / n,
                                                             {a: round(100 * b / n) for a, b in sorted(c["다른"].items(), key=lambda z: -z[1])}, 100 * c["없음"] / n))
            print("  자리 %.2f: " % t + " | ".join(line))
        res["모델"][k]["자리혼동"] = conf[k]
    json.dump(res, open(os.path.join(RESULTS, "experiments", "aihub_s1_ceiling.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
