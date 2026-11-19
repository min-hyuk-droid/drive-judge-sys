# -*- coding: utf-8 -*-
"""정답 세트 사진에 검출기 + 부위 모델을 한 번 돌려 판정 입력(dp, parts)을 저장 — 판정 규칙 버전끼리 빠르게 비교하려고
사용  python -I src/analysis/judge_inputs_cache.py judge_gt judge_gt2
출력  data/cache/judge_inputs_<세트>.pkl  {id: {"W","H","dp":[{cls,conf,mask(RLE)}], "parts":[(name,conf,RLE)]}}
"""
import os, pickle, sys
import numpy as np
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, CACHE  # noqa: E402
import run_photo as rp  # noqa: E402
import judge as J  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
for SET in sys.argv[1:]:
    out = {}
    d = os.path.join(DATA, SET, "images")
    for k, f in enumerate(sorted(os.listdir(d))):
        img = rp.imread(os.path.join(d, f))
        preds = rp.ensemble(rp.member_preds(img))
        if rp.REFINE:
            preds = rp.refine_small(img, preds)
        dp = rp.to_decide_preds(img, preds)
        parts = [(n, cf, mu.encode(np.asfortranarray(m.astype(np.uint8)))) for n, cf, m in J.part_preds(img)]
        out[os.path.splitext(f)[0]] = {"W": img.shape[1], "H": img.shape[0], "dp": dp, "parts": parts}
        if k % 50 == 0:
            print(SET, k, flush=True)
    pickle.dump(out, open(os.path.join(CACHE, "judge_inputs_%s.pkl" % SET), "wb"))
    print("저장", SET, len(out), flush=True)
