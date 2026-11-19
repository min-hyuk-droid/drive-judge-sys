# -*- coding: utf-8 -*-
"""판정 규칙 버전 비교 (저장된 검출 · 부위 결과로) — 11/19 v3 → v4 (법령 대조 변경) 영향 확인용, 규칙 고르기용 아님
조건  사진만 (카드 · 운전자 답 없음) / 운전자 답 (정답 판정 때 체크한 근거로 만든 답 — 정직하게 답했을 때의 상한)
사용  python -I src/analysis/judge_compare.py
출력  results/experiments/judge_compare_v3_v4.json
"""
import csv, importlib, json, os, pickle, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, CACHE, RESULTS_EXP  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SETS = {"judge_gt": "judge_gt_성민혁_2차.csv", "judge_gt2": "judge_gt2_성민혁_새100.csv"}
MODS = {"v2": "judge_백업_1119_v2", "v3": "judge_백업_1119_v3", "v4": "judge"}
LV = ["운행 가능", "점검 권장", "수리 필요"]


def answers_from_tags(tags):
    t = [x for x in tags.split("|") if x]
    has = lambda w: any(w in x for x in t)
    size = "large" if has("매우 큼") else "medium" if has("찌그러짐 중간") else "small" if has("찌그러짐 작음") else None
    return {"size": size, "loose": has("이격") or None, "lamp_damage": has("램프 손상") or None, "paint": has("도장 벗겨짐") or None,
            "sharp": has("날카롭게") or None}
    # 'tire' 는 만들지 않음 (11/19 사용자 확인: '타이어 손상' 체크를 타이어 · 휠 긁힘에도 썼음 → 옆면 찢어짐 답으로 바꾸면 틀림)


def stats(gt, pred, ids):
    rep = [i for i in ids if gt[i] == "수리 필요"]; ok = [i for i in ids if gt[i] == "운행 가능"]
    three = [i for i in ids if gt[i] in LV and pred[i] in LV]
    return {"위험오류": "%d/%d" % (sum(pred[i] == "운행 가능" for i in rep), len(rep)),
            "수리→수리": "%d/%d" % (sum(pred[i] == "수리 필요" for i in rep), len(rep)),
            "운행→운행": "%d/%d" % (sum(pred[i] == "운행 가능" for i in ok), len(ok)),
            "과잉경보(운행→수리)": "%d/%d" % (sum(pred[i] == "수리 필요" for i in ok), len(ok)),
            "3단계일치%": round(100 * np.mean([gt[i] == pred[i] for i in three]), 1)}


res = {}
for SET, csvname in SETS.items():
    inp = pickle.load(open(os.path.join(CACHE, "judge_inputs_%s.pkl" % SET), "rb"))
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(DATA, SET, csvname), encoding="utf-8-sig"))}
    gt = {i: r["grade"] for i, r in rows.items()}
    ids = sorted(gt)
    preds = {}
    for v, mod in MODS.items():
        J = importlib.import_module(mod)
        for cond in ("사진만", "운전자답"):
            p = {}
            for i in ids:
                x = inp[i]
                parts = [(n, cf, __import__("pycocotools.mask", fromlist=["mask"]).decode(m).astype(bool)) for n, cf, m in x["parts"]]
                ans = answers_from_tags(rows[i]["tags"]) if cond == "운전자답" else None
                p[i] = J.judge(x["dp"], parts, x["W"], x["H"], answers=ans)["level"]
            preds[(v, cond)] = p
    out = {}
    for cond in ("사진만", "운전자답"):
        a, b = preds[("v3", cond)], preds[("v4", cond)]
        out.setdefault("v2_" + cond, stats(gt, preds[("v2", cond)], ids))
        changed = [i for i in ids if a[i] != b[i]]
        out[cond] = {"v3": stats(gt, a, ids), "v4": stats(gt, b, ids),
                     "바뀐사진": [{"id": i, "정답": gt[i], "v3": a[i], "v4": b[i]} for i in changed],
                     "바뀐방향": dict(collections.Counter("%s→%s" % (a[i], b[i]) for i in changed))}
    res[SET] = out
json.dump(res, open(os.path.join(RESULTS_EXP, "judge_compare_v3_v4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for SET, out in res.items():
    for cond, o in out.items():
        if cond.startswith("v2_"):
            print("==", SET, cond, o); continue
        print("==", SET, cond); print("  v3", o["v3"]); print("  v4", o["v4"]); print("  바뀐 방향", o["바뀐방향"])
        for c in o["바뀐사진"]:
            print("   ", c)
