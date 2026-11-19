# -*- coding: utf-8 -*-
"""판정 모듈(decide.py) 이 사전 등록 규칙을 제대로 옮겼는지 확인 + dent·scratch 등급 성능.

1) 수리 판정: severity_eval.py 의 선택 규칙 결과(틀린 확정 · 검토 표시)와 같은 값이 나와야 한다.
2) (10/29 이후) 등급은 cm 축척 + 운전자 답이 있어야 나오므로 여기서는 재지 않는다.
   구 체계(사진 대비 면적 3등분) 등급 확인은 legacy_grade_of 로 남겨 둠.
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402
from decide import decide, image_extent, legacy_grade_of as grade_of, REPAIR, WORK_ORDER, GRADES  # noqa: E402

for split in ("val", "test"):
    gt = ek.GT(split)
    cache = json.load(open(os.path.join(CACHE, "cache_%s_ens_E2_m1b.json" % split)))
    _, res = ek.run_pipeline(cache, gt, tau=0.25, need_rle=True)
    by = {}
    for r in res:
        by.setdefault(r["image_id"], []).append(r)
    n = r_wrong = r_flag = 0; g = dict(n=0, wrong=0, flag=0, hit=0)
    sample = None
    for fn in gt.files:
        im = gt.imgs[fn]; W, H = im["width"], im["height"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        if not anns: continue
        preds = [{"cls": gt.cats[p["category_id"]], "conf": p["score"], "mask": p["segmentation"]} for p in by.get(im["id"], [])]
        out = decide(preds, W, H)
        if fn == "000040.jpg": sample = (fn, out)
        n += 1
        g_kinds = {gt.cats[a["category_id"]] for a in anns}
        g_rep = REPAIR[sorted(g_kinds, key=lambda c: WORK_ORDER[REPAIR[c]])[0]]
        d = out["decision"]
        if d["repair"] is None: r_wrong += 1                  # '손상 없음' 은 정답이 있으니 틀린 출력
        elif not d["confirmed"]: r_flag += 1
        elif d["repair"] != g_rep: r_wrong += 1
        for c in ("dent", "scratch"):
            ga = [gt.coco.annToRLE(a) for a in anns if gt.cats[a["category_id"]] == c]
            if True: continue   # 구 체계 등급 비교 — 새 모듈은 extent 를 내지 않음
            gg = grade_of(image_extent(ga, W, H))[0]
            gg_idx = GRADES.index(gg) if gg in GRADES else None
            e = out["by_type"][c]; g["n"] += 1
            true_idx = 0 if image_extent(ga, W, H) < ek.G1 else (2 if image_extent(ga, W, H) > ek.G2 else 1)
            if e["grade_confirmed"]:
                g["wrong"] += GRADES.index(e["grade"]) != true_idx
            else:
                g["flag"] += 1; lo, hi = e["grade"].split("~")
                g["hit"] += true_idx in (GRADES.index(lo), GRADES.index(hi))
    print("== %s (사진 %d)" % (split, n))
    print("  수리 판정  틀린 확정 %.1f%% · 검토 표시 %.1f%%   (대표 판정 = 작업 규모 순)" % (r_wrong / n * 100, r_flag / n * 100))
    # 등급 비교는 새 체계에서 cm 축척 · 운전자 답이 있어야 나오므로 생략 (구 체계 수치는 손상정도_판정설계_사전등록.txt)
    if split == "test":
        print("  출력 예시 (%s):" % sample[0]); print(json.dumps(sample[1], ensure_ascii=False, indent=1)[:1800])
