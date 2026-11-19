# -*- coding: utf-8 -*-
"""운행 판정 정답 200장 — 일치도 / 판정 모듈 평가 (절차 docs/analysis/판정정답_200장_절차.txt)

사용
  python -I src/analysis/judge_eval.py agree                두 평가자 일치도 (data/judge_gt/judge_gt_*.csv 두 개)
  python -I src/analysis/judge_eval.py run                  판정 모듈을 200장에 돌려 저장 (사진만, 운전자 답 · 카드 없음)
  python -I src/analysis/judge_eval.py score <정답 csv>      정답(합의본)과 비교 — 기준 확정 후 한 번만
  옵션 --set judge_gt2 (새 100장) · --module judge_백업_1119_v2 (예전 규칙). run · score 에 같은 옵션을 줌
출력  results/experiments/judge_agree.json · data/cache/judge_pred_200.json · results/experiments/judge_eval.json
"""
import csv, glob, json, os, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, CACHE, RESULTS_EXP  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
_arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
SET = _arg("--set", "judge_gt")                 # judge_gt (200장) · judge_gt2 (새 100장)
MOD = _arg("--module", "judge")                 # judge (지금 v3) · judge_백업_1119_v2
G = os.path.join(DATA, SET)
TAG = "200" if SET == "judge_gt" and MOD == "judge" else "%s_%s" % (SET, MOD)
PRED = os.path.join(CACHE, "judge_pred_%s.json" % TAG)
EVAL = os.path.join(RESULTS_EXP, "judge_eval.json" if TAG == "200" else "judge_eval_%s.json" % TAG)
LV = ["운행 가능", "점검 권장", "수리 필요"]
UND = "판정 불가"


def load(p):
    return {r["id"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


def wkappa(a, b, k=3):
    """2차 가중 카파 (순서형)."""
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


mode = sys.argv[1] if len(sys.argv) > 1 else "agree"
if mode == "agree":
    fs = sorted(glob.glob(os.path.join(G, "judge_gt_*.csv")))
    assert len(fs) == 2, "평가자 csv 두 개가 필요함: %s" % fs
    A, B = load(fs[0]), load(fs[1])
    ids = sorted(A)
    both = [i for i in ids if A[i]["grade"] in LV and B[i]["grade"] in LV]
    a = [LV.index(A[i]["grade"]) for i in both]; b = [LV.index(B[i]["grade"]) for i in both]
    tab = collections.Counter((A[i]["grade"], B[i]["grade"]) for i in ids)
    res = {"평가자": [os.path.basename(f) for f in fs], "사진": len(ids), "둘다_3단계": len(both),
           "단순일치": 100 * np.mean([x == y for x, y in zip(a, b)]), "가중카파": float(wkappa(a, b)),
           "판정불가": {"A만": sum(A[i]["grade"] == UND and B[i]["grade"] != UND for i in ids),
                     "B만": sum(B[i]["grade"] == UND and A[i]["grade"] != UND for i in ids),
                     "둘다": sum(A[i]["grade"] == UND and B[i]["grade"] == UND for i in ids)},
           "표": {"%s / %s" % k: v for k, v in sorted(tab.items())},
           "어긋남": [i for i in ids if A[i]["grade"] != B[i]["grade"]]}
    json.dump(res, open(os.path.join(RESULTS_EXP, "judge_agree.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "어긋남"}, ensure_ascii=False, indent=1), "\n어긋남", len(res["어긋남"]), "장")

elif mode == "run":
    import importlib
    judge = importlib.import_module(MOD)
    out = {}
    for f in sorted(os.listdir(os.path.join(G, "images"))):
        _, _, r = judge.run(os.path.join(G, "images", f), card=False)
        out[os.path.splitext(f)[0]] = {"level": r["level"], "reasons": r.get("reasons"),
                                       "items": [{k: it[k] for k in ("type", "conf", "part", "level", "why")} for it in r["items"]]}
    meta = {k: getattr(judge, k) for k in ("SMALL_CM", "HUGE_CM", "SCRATCH_LONG_CM", "LAMP_BIG_FRAC", "MANY", "MULTI_FRAC", "PART_WEIGHTS")}
    meta["조건"] = "사진만 (카드 · 운전자 답 없음)"; meta["모듈"] = MOD; meta["세트"] = SET
    json.dump({"meta": meta, "pred": out}, open(PRED, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장", len(out), meta)

elif mode == "score":
    gt = load(sys.argv[2])
    P = json.load(open(PRED, encoding="utf-8"))
    pred = P["pred"]
    key = json.load(open(os.path.join(G, "key.json"), encoding="utf-8"))
    ids = sorted(gt)

    def stats(ids):
        rep = [i for i in ids if gt[i]["grade"] == "수리 필요"]
        ok = [i for i in ids if gt[i]["grade"] == "운행 가능"]
        three = [i for i in ids if gt[i]["grade"] in LV and pred[i]["level"] in LV]
        return dict(사진=len(ids), 정답수리=len(rep),
                    위험오류=100 * np.mean([pred[i]["level"] == "운행 가능" for i in rep]) if rep else None,
                    위험오류_건=sum(pred[i]["level"] == "운행 가능" for i in rep),
                    수리를수리로=100 * np.mean([pred[i]["level"] == "수리 필요" for i in rep]) if rep else None,
                    과잉경보=100 * np.mean([pred[i]["level"] == "수리 필요" for i in ok]) if ok else None,
                    일치=100 * np.mean([gt[i]["grade"] == pred[i]["level"] for i in three]) if three else None,
                    모듈_판정불가=100 * np.mean([pred[i]["level"] == UND for i in ids]))
    res = {"meta": P["meta"], "전체": stats(ids)}
    rng = np.random.default_rng(0)
    bs = [stats(list(rng.choice(ids, len(ids)))) for _ in range(1000)]
    res["2σ"] = {k: 2 * float(np.std([b[k] for b in bs if b[k] is not None])) for k in ("위험오류", "수리를수리로", "과잉경보", "일치")}
    n = res["전체"]["정답수리"]; e = res["전체"]["위험오류_건"]
    res["위험오류_95상한"] = 100 * 3 / n if e == 0 and n else None   # 3의 규칙
    res["혼동표"] = {g: dict(collections.Counter(pred[i]["level"] for i in ids if gt[i]["grade"] == g)) for g in LV + [UND]}
    res["묶음별"] = {s: stats([i for i in ids if key[i]["묶음"] == s]) for s in sorted({v["묶음"] for v in key.values()})}
    res["위험오류_사진"] = [i for i in ids if gt[i]["grade"] == "수리 필요" and pred[i]["level"] == "운행 가능"]
    json.dump(res, open(EVAL, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
