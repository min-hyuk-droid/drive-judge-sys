# -*- coding: utf-8 -*-
"""본 학습 S1 평가 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt

R0-a 와 후보를 같은 코드로 비교: 대표 표본 3,000장(AI Hub 검증 절반) · CarDD val. 검사 절반은 쓰지 않는다.
시드 노이즈 = C1 과 C1-s7 의 차이.
사용  python src/analysis/aihub_s1_eval.py      (models/ 에 있는 후보만 잼)
출력  results/experiments/aihub_s1_eval.json · 화면 표
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, CACHE, RESULTS, MODELS, IMAGES  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import evalkit as ek  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CAND = {"R0-a": "cardd_v8s_640_s42", "C1": "cardd_s1_c1_last", "C1-s7": "cardd_s1_c1_s7_last",
        "C2": "cardd_s1_c2_last", "C3": "cardd_s1_c3_last"}
D = os.path.join(DATA, "aihub_full", "val3k")
E.LBL = os.path.join(D, "labels")
paths = sorted(os.path.join(D, "images", f) for f in os.listdir(os.path.join(D, "images")))
val_paths = [os.path.join(IMAGES["val"], f) for f in ek.GT("val").files]

rows = {}
for k, w in CAND.items():
    if not os.path.exists(os.path.join(MODELS, w + ".pt")):
        print("없음 — 건너뜀:", k, w); continue
    ca = P.predict(w, paths, os.path.join(CACHE, "cache_aihubval3k_%s.json" % w))
    cc = P.predict(w, val_paths, os.path.join(CACHE, "cache_val_single_%s.json" % w))
    rows[k] = {"AI Hub": [E.per_image(im) for im in E.load_aihub(ca)], "CarDD val": [E.per_image(im) for im in P.cardd_imgs(cc)]}
    for s, r in rows[k].items():
        t = E.summarize(r)
        print("%-6s | %-9s | " % (k, s) + "  ".join("%s %.1f" % (g, t[g]["사진유형찾기"]) for g in E.GROUPS),
              "| 정답 밖 %.2f/장" % t["정답밖예측_장당"], flush=True)

res = {}
for s in ("AI Hub", "CarDD val"):
    print("\n== %s  사진 속 유형 찾기, R0-a 대비 차이 ± 짝지은 2σ" % s)
    for k in rows:
        if k == "R0-a":
            continue
        pr = P.paired(rows["R0-a"][s], rows[k][s], n=300)
        print("  %-6s " % k + "  ".join("%s %+5.1f ±%3.1f" % (g, pr[(g, "사진유형찾기")][2], pr[(g, "사진유형찾기")][3]) for g in E.GROUPS))
        res["%s|%s" % (s, k)] = {"%s|%s" % x: v for x, v in pr.items()}
if "C1" in rows and "C1-s7" in rows:
    a, b = E.summarize(rows["C1"]["AI Hub"]), E.summarize(rows["C1-s7"]["AI Hub"])
    noise = {g: round(float(abs(a[g]["사진유형찾기"] - b[g]["사진유형찾기"])), 1) for g in E.GROUPS}
    print("\n시드 노이즈 (C1 vs C1-s7, AI Hub):", noise)
    res["시드노이즈"] = noise
json.dump(res, open(os.path.join(RESULTS, "experiments", "aihub_s1_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
