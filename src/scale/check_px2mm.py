# -*- coding: utf-8 -*-
"""decide 의 cm 경로 확인 (11/2) — 카드 합성 test 사진을 run_photo 로 처음부터 돌려 비교.

  정답    같은 예측 마스크를 정답 호모그래피로 편 최대 길이 (합성 시험의 '마스크 오차 없는 축척' 기준)
  새 경로 decide(px2mm = 검출한 카드의 호모그래피)  ← 합성 시험과 같은 계산
  옛 경로 decide(mm_per_px = 카드 긴 변 85.60mm / 사진 속 긴 변 화소)  ← 11/1 까지의 연결 방식
  → 축척 오차만 비교 (손상 마스크 오차는 둘이 같음). 카드 폭 15% 이상 사진만.
사용  python src/scale/check_px2mm.py [장수=60]
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import *  # noqa: F401,F403,E402
import run_photo as rp  # noqa: E402
from decide import decide, length_cm, TAU_AREA, GRADED  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
SD = os.path.join(DATA, "card_synth")
meta = [m for m in json.load(open(os.path.join(SD, "meta_test.json"))) if m["card_width_frac"] >= 0.15]
rng = np.random.default_rng(0)
meta = [meta[i] for i in sorted(rng.choice(len(meta), min(N, len(meta)), replace=False))]

rows = []
for k, m in enumerate(meta):
    path = os.path.join(SD, "images", "test", m["name"] + ".jpg")
    img, dp, res = rp.run(path)
    if res["card"] is None:
        rows.append({"name": m["name"], "found": False}); continue
    H, W = img.shape[:2]
    q = np.array(res["card"]["corners"]); e = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    mmpp = 85.60 / (max(e[0] + e[2], e[1] + e[3]) / 2)
    old = decide(dp, W, H, mm_per_px=mmpp, card_width_frac=res["card"]["width_frac"])
    true_px2mm = np.linalg.inv(np.array(m["H_mm2px"]))
    for c in GRADED:
        if c not in res["by_type"] or res["by_type"][c].get("length_cm") is None:
            continue
        big = [p for p in dp if p["cls"] == c and p["conf"] >= TAU_AREA]
        t = max(length_cm(p["mask"], true_px2mm) for p in big)
        rows.append({"name": m["name"], "found": True, "cls": c, "true": t,
                     "new": res["by_type"][c]["length_cm"], "old": old["by_type"][c]["length_cm"]})
    if k % 10 == 0:
        print("  %d/%d" % (k, len(meta)), flush=True)

found = [r for r in rows if r.get("found")]
L = [r for r in found if "cls" in r]
miss = sum(1 for r in rows if not r["found"])
print("사진 %d장 (카드 폭 15%% 이상), 카드 못 찾음 %d, 비교한 손상 유형 %d (cm 가 나온 dent · scratch)" % (len(meta), miss, len(L)))
for key in ("new", "old"):
    err = np.array([abs(r[key] / r["true"] - 1) for r in L]) * 100
    print("  %-3s 축척 오차  중앙값 %.1f%%  90%% %.1f%%  최대 %.1f%%" % (key, np.median(err), np.percentile(err, 90), err.max()))
json.dump(rows, open(os.path.join(RESULTS, "experiments", "check_px2mm.json"), "w"), indent=1)
