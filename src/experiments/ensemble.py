# -*- coding: utf-8 -*-
"""모델 앙상블 — 이미 학습한 모델들의 예측을 합친다 (추가 학습 없음).

사용
    python src/experiments/ensemble.py <split> <이름> <캐시1> <캐시2> [<캐시3> ...]
    python src/experiments/ensemble.py <split> <이름> --route crack=<캐시B> <캐시A>
        (라우팅: crack 은 캐시B 에서, 나머지는 캐시A 에서 그대로 가져옴)

합치는 방법 (Weighted Boxes Fusion 과 같은 원리, 마스크는 대표 하나)
  - 모든 모델의 예측을 신뢰도 순으로 보며, 같은 유형이고 박스 IoU >= 0.55 이면 한 묶음.
  - 묶음의 신뢰도 = (묶음 안 신뢰도 합) / 모델 수. 여러 모델이 같은 곳을 짚으면 높아지고,
    한 모델만 짚은 예측은 낮아진다.
  - 박스·마스크는 묶음에서 신뢰도가 가장 높은 예측의 것을 쓴다.
  저장: data/cache/cache_<split>_ens_<이름>.json (cache_preds.py 와 같은 형식)

[결과 보기 전에 정한 것 — 2026-09-29]
  후보 (val)
    E1  R0-a + R0-b                (640 두 시드)
    E2  R0-a + R0-b + R1           (640 두 시드 + 1024)
    E3  라우팅: crack 은 R1, 나머지는 R0-a
  판정  judge_train.py (학습 노이즈 R0-a vs R0-b 와 부트스트랩 2σ 를 모두 넘어야 개선/악화)
  채택  주 지표(AP dent·scratch·crack, 작은 손상 정탐률, crack 정탐률) 중 하나 이상 개선,
        주 지표 악화 없음, 오탐/장 증가 0.2 이하 (compare_caches.py).
        여럿이 통과하면 mAP 가 가장 높은 것. 통과한 것만 test 1회.
  주의  R0-b 는 노이즈 기준이면서 E1·E2 의 구성원이기도 하다. 노이즈 기준은 '단일 모델의 시드 흔들림'으로 쓴다.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT, NAME = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
IOU = 0.55


def load(n): return json.load(open(os.path.join(CACHE, n + ".json")))


def box_iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - it
    return it / u if u > 0 else 0.


out = {}
if args[0] == "--route":
    cls, cb = args[1].split("=", 1); ca = args[2]
    A, B = load(ca), load(cb)
    for f in A:
        out[f] = [p for p in A[f] if p[0] != cls] + [p for p in B.get(f, []) if p[0] == cls]
    src = "route %s<-%s, rest<-%s" % (cls, cb, ca)
else:
    C = [load(n) for n in args]; M = len(C)
    for f in C[0]:
        allp = sorted([p for c in C for p in c.get(f, [])], key=lambda z: -z[1])
        groups = []                       # [대표 예측, 신뢰도 합]
        for p in allp:
            for g in groups:
                if g[0][0] == p[0] and box_iou(g[0][2], p[2]) >= IOU:
                    g[1] += p[1]; break
            else:
                groups.append([p, p[1]])
        out[f] = [[g[0][0], round(min(1.0, g[1] / M), 5), g[0][2], g[0][3]] for g in groups]
        out[f].sort(key=lambda z: -z[1]); out[f] = out[f][:100]
    src = " + ".join(args)
p = os.path.join(CACHE, "cache_%s_ens_%s.json" % (SPLIT, NAME))
json.dump(out, open(p, "w"), separators=(",", ":"))
print("%s -> %s · 예측 %d건" % (src, os.path.basename(p), sum(len(v) for v in out.values())))
