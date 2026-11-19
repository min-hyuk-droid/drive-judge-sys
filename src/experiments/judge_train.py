# -*- coding: utf-8 -*-
"""학습을 바꾼 실험(R1 등)을 미리 정한 기준으로 판정한다.

사용
    python src/experiments/judge_train.py <split> <기준 캐시> <노이즈용 캐시> <후보 캐시>
    예) python src/experiments/judge_train.py val cache_val_640_cardd_v8s_640_s42 \
            cache_val_640_cardd_v8s_640_s7 cache_val_1024_cardd_v8s_1024_s42
    필요: results/hard3_<캐시>.json (hard3_failure.py) 세 개

기준 (docs/analysis/학습노이즈_R0ab_및_R1판정기준.txt, R1 결과 보기 전에 작성)
    후보 - 기준 이 (a) 학습 노이즈 |기준 - 노이즈용| 와 (b) 짝지은 부트스트랩 2σ 를 모두 넘으면 개선.
    주 지표: AP dent/scratch/crack · 작은 손상 정탐률 · crack 정탐률
    보조 지표: mAP · 3종 정탐률
"""
import json, os, sys, collections, contextlib, io
import numpy as np
import evalkit as ek

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT, BASE, NOISE, CAND = sys.argv[1:5]
# 선택: 6번째 인자 = 노이즈 짝의 기준 캐시. 주면 학습 노이즈를 |NOISE_BASE - NOISE| 로 잰다
# (예: 앙상블 E2 대비 판정 시에도 노이즈는 단일 모델 시드 차이 R0-a vs R0-b 로)
NOISE_BASE = sys.argv[5] if len(sys.argv) > 5 else BASE
HARD = ["dent", "scratch", "crack"]
NB = 300
rng = np.random.default_rng(0)
gt = ek.GT(SPLIT)


def ap_eval(cache_name):
    out, res = ek.run_pipeline(json.load(open(os.path.join(CACHE, cache_name + ".json"))), gt, tau=0.25)
    return ek.MapEval(gt, res)


def ap_on(ev, ids):
    """이미지 목록(중복 허용)에서 전체 mAP 와 클래스별 AP."""
    E = ev.E; pe = E._paramsEval
    pos = {iid: n for n, iid in enumerate(pe.imgIds)}
    sel = [pos[i] for i in ids]
    K0, A0, I0 = len(pe.catIds), len(pe.areaRng), len(pe.imgIds)
    saved = (E.evalImgs, list(pe.imgIds), list(E.params.imgIds))
    new = []
    for k in range(K0):
        for a in range(A0):
            b = k * A0 * I0 + a * I0
            new.extend(saved[0][b + i] for i in sel)
    fake = list(range(len(sel)))
    try:
        E.evalImgs = new; pe.imgIds = fake; E.params.imgIds = fake
        with contextlib.redirect_stdout(io.StringIO()):
            E.accumulate()
        prec = E.eval["precision"]
        out = {}
        for k, cid in enumerate(E.params.catIds):
            p = prec[:, :, k, 0, -1]; p = p[p > -1]
            out[gt.cats[cid]] = float(p.mean() * 100) if p.size else float("nan")
        p = prec[:, :, :, 0, -1]; p = p[p > -1]
        out["mAP"] = float(p.mean() * 100)
        return out
    finally:
        E.evalImgs, pe.imgIds, E.params.imgIds = saved


def recall_rows(cache_name):
    d = json.load(open(os.path.join(RESULTS, "hard3_%s.json" % cache_name), encoding="utf-8"))
    return {r["id"]: r for r in d["gt"] if r["cls"] in HARD}


def recall(recs, files=None, f=lambda r: True):
    by = collections.defaultdict(list)
    for r in recs.values():
        if f(r): by[r["file"]].append(r["type"] == "정탐")
    fs = files if files is not None else list(by)
    hit = sum(sum(by[x]) for x in fs); tot = sum(len(by[x]) for x in fs)
    return hit / tot * 100 if tot else float("nan")


ALL = list(dict.fromkeys([BASE, NOISE, CAND, NOISE_BASE]))
EV = {n: ap_eval(n) for n in ALL}
RC = {n: recall_rows(n) for n in ALL}
ids = EV[BASE].all_ids
files = sorted({r["file"] for r in RC[BASE].values()})
RF = {"작은 손상 정탐률": lambda r: r["small"], "crack 정탐률": lambda r: r["cls"] == "crack",
      "3종 정탐률": lambda r: True, "dent 정탐률": lambda r: r["cls"] == "dent",
      "scratch 정탐률": lambda r: r["cls"] == "scratch"}

pt = {n: ap_on(EV[n], ids) for n in EV}
for n in EV:
    for k, f in RF.items(): pt[n][k] = recall(RC[n], None, f)

# 짝지은 부트스트랩: 같은 이미지 표본에서 후보 - 기준
boot = collections.defaultdict(list)
fid = {im["file_name"]: im["id"] for im in gt.j["images"]}
for _ in range(NB):
    s_ids = rng.choice(ids, size=len(ids), replace=True)
    a, c = ap_on(EV[BASE], s_ids), ap_on(EV[CAND], s_ids)
    for k in ["mAP"] + HARD: boot[k].append(c[k] - a[k])
    s_f = [files[i] for i in rng.integers(0, len(files), len(files))]
    for k, f in RF.items(): boot[k].append(recall(RC[CAND], s_f, f) - recall(RC[BASE], s_f, f))

PRIMARY = HARD + ["작은 손상 정탐률", "crack 정탐률"]
SECOND = ["mAP", "3종 정탐률", "dent 정탐률", "scratch 정탐률"]
L = ["%s · 기준 %s · 노이즈 %s vs %s · 후보 %s" % (SPLIT, BASE, NOISE_BASE, NOISE, CAND), "",
     "%-18s %8s %8s %8s %9s %9s %9s  %s" % ("지표", "기준", "노이즈용", "후보", "후보-기준", "학습노이즈", "부트2σ", "판정")]
verdict = {}
for k in PRIMARY + SECOND:
    b, nz, c = pt[BASE][k], pt[NOISE][k], pt[CAND][k]
    d, gap, s2 = c - b, abs(pt[NOISE_BASE][k] - nz), 2 * float(np.std(boot[k]))
    if d > gap and d > s2: v = "개선"
    elif -d > gap and -d > s2: v = "악화"
    else: v = "판정 불가(노이즈 이내)"
    verdict[k] = dict(base=b, noise=nz, cand=c, diff=d, train_noise=gap, boot2s=s2, verdict=v)
    L.append("%-18s %8.2f %8.2f %8.2f %+9.2f %9.2f %9.2f  %s%s" % (k, b, nz, c, d, gap, s2, v,
             "   (주 지표)" if k in PRIMARY else ""))
print("\n".join(L))
tag = "judge_%s__%s" % (BASE, CAND)
open(os.path.join(RESULTS_EXP, tag + ".txt"), "w", encoding="utf-8").write("\n".join(L))
json.dump(verdict, open(os.path.join(RESULTS_EXP, tag + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
