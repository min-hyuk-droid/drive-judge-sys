# -*- coding: utf-8 -*-
"""작은 예측에만 신뢰도 기준을 낮추기 — 문제 A, 판정 규칙 층위 (학습·추론 그대로).

사용
    python src/experiments/small_tau.py <split> <캐시 이름> <작은 예측 기준 ts>
    예) python src/experiments/small_tau.py val cache_val_640_cardd_v8s_640_s42 0.10

근거: 작은 손상 미탐 중 '확신 부족'(맞게 그렸으나 신뢰도 < 0.25) 이 7.0%p (val).
방법: dent·scratch·crack 예측 중 원본 박스 넓이 < 128² 이고 신뢰도가 [ts, 0.25) 인 것을
      0.25 바로 위로 올린다 (순서는 유지, 기존 0.25 이상 예측보다는 아래).
      나머지 예측은 그대로. 결과는 새 캐시로 저장해 기존 평가 도구(0.25 기준)를 그대로 쓴다.
      -> data/cache/<캐시>_st<ts*100>.json

[결과 보기 전에 정한 것]
  후보    ts = 0.15 · 0.10 · 0.05 (검증셋)
  판정    judge_train.py 기준 (학습 노이즈 R0-b + 부트스트랩 2σ 모두 넘어야 개선)
  채택    '작은 손상 정탐률' 개선 + 주 지표(AP dent/scratch/crack) 중 악화 없음
          + 오탐/장 증가가 0.2 이하 (compare_caches.py)
          여럿이 통과하면 오탐 증가가 가장 작은 것. 통과 없으면 채택 안 함.
  테스트셋은 채택된 것만 1회.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT, CN, TS = sys.argv[1], sys.argv[2], float(sys.argv[3])
HARD = {"dent", "scratch", "crack"}
S_TH, TAU = 128 ** 2, 0.25
src = json.load(open(os.path.join(CACHE, CN + ".json")))
out, n_up = {}, 0
for f, items in src.items():
    new = []
    for cls, conf, box, poly in items:
        if cls in HARD and TS <= conf < TAU and (box[2] - box[0]) * (box[3] - box[1]) < S_TH:
            conf = round(TAU + (conf - TS) / (TAU - TS) * 1e-4, 7); n_up += 1
        new.append([cls, conf, box, poly])
    out[f] = new
name = "%s_st%02d" % (CN, round(TS * 100))
json.dump(out, open(os.path.join(CACHE, name + ".json"), "w"), separators=(",", ":"))
print("올린 예측 %d건 -> %s" % (n_up, name))
