# -*- coding: utf-8 -*-
"""AI Hub 차량 파손 이미지(dataSetSn=581) 샘플 1,200장에 최종 검출기(E2 + M1-b)를 돌려 예측을 저장.

run_photo.py 와 같은 계산 (E2 세 모델 → 앙상블 → M1-b). 신뢰도 0.05 이상만 저장.
중간에 끊겨도 이어서 돈다 (이미 저장된 사진은 건너뜀).
출력 data/cache/cache_aihub581_sample_E2m1b.json  {file_name: [[cls, conf, box, poly], ...]}
사용  python src/analysis/aihub_run.py [--limit N]
"""
import json, os, sys, glob, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import *  # noqa: F401,F403,E402
import run_photo as rp  # noqa: E402

SRC = os.path.join(EXTERNAL, "aihub581_sample", "원천데이터", "TS_damage", "damage")
OUT = os.path.join(CACHE, "cache_aihub581_sample_E2m1b.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(SRC, "*.jpg")))[:a.limit]
    done = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    t0 = time.time(); n = 0
    for f in files:
        fn = os.path.basename(f)
        if fn in done:
            continue
        img = rp.imread(f)
        preds = rp.refine_small(img, rp.ensemble(rp.member_preds(img)))
        done[fn] = [p for p in preds if p[1] >= 0.05]
        n += 1
        if n % 20 == 0:
            json.dump(done, open(OUT, "w", encoding="utf-8"))
            print("%d / %d  (%.1f s/장)" % (len(done), len(files), (time.time() - t0) / n), flush=True)
    json.dump(done, open(OUT, "w", encoding="utf-8"))
    print("끝 %d장" % len(done))
