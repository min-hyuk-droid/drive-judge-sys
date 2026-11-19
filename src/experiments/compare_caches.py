# -*- coding: utf-8 -*-
"""두 예측 캐시를 같은 이미지에서 짝지어 비교한다 (신뢰도 0.25, 후처리 없음).

사용
    python src/experiments/compare_caches.py <split> <기준 캐시 이름> <비교 캐시 이름>
    예) python src/experiments/compare_caches.py val cache_val_640_cardd_v8s_640_s42 cache_val_640_cardd_v8s_640_s42_sam21_t

유의 표시는 짝지은 부트스트랩 차이가 2σ 를 넘을 때만 붙인다.
"""
import json, os, sys
import evalkit as ek

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

SPLIT, A, B = sys.argv[1:4]
KEYS = ["mAP", "미탐률", "작은손상_미탐률", "얇은손상_미탐률", "오분류율", "오탐_장당", "중복검출_장당",
        "항목수_불일치", "등급_불일치", "수리판정_불일치", "면적비_중앙값"]
gt = ek.GT(SPLIT)
R = {}
for n in (A, B):
    out, res = ek.run_pipeline(json.load(open(os.path.join(CACHE, n + ".json"))), gt, tau=0.25)
    rows = ek.image_stats(out, gt); s = ek.summarize(rows); ev = ek.MapEval(gt, res); s["mAP"] = ev.mAP()
    R[n] = dict(rows=rows, s=s, ev=ev, pc=ev.per_class())
d = ek.paired_bootstrap(R[A]["rows"], R[B]["rows"], n=300)
d["mAP"] = ek.paired_map_noise(R[A]["ev"], R[B]["ev"], n=100)
lines = ["%s · 기준 %s · 비교 %s" % (SPLIT, A, B), "%-16s %10s %10s %10s %8s" % ("지표", "기준", "비교", "차이", "2σ")]
for k in KEYS:
    mu_, sd = d[k]; diff = R[B]["s"][k] - R[A]["s"][k]
    lines.append("%-16s %10.3f %10.3f %+10.3f %8.3f %s" % (k, R[A]["s"][k], R[B]["s"][k], diff, 2 * sd,
                 "유의" if sd > 0 and abs(mu_) > 2 * sd else ""))
lines.append(""); lines.append("클래스별 Mask AP")
for c in R[A]["pc"]:
    lines.append("%-16s %10.1f %10.1f %+10.1f" % (c, R[A]["pc"][c], R[B]["pc"][c], R[B]["pc"][c] - R[A]["pc"][c]))
print("\n".join(lines))
open(os.path.join(RESULTS_EXP, "compare_%s__%s.txt" % (A, B)), "w", encoding="utf-8").write("\n".join(lines))
