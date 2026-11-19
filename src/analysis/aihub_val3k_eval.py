# -*- coding: utf-8 -*-
"""전체 데이터 검증 표본(차 3,000대, 차마다 1장)으로 지금 모델과 파일럿 모델 다시 재기.

샘플 1,200장은 전체를 대표하지 않음 (800×600 이 1% vs 전체 84%, 손상도 더 작게 찍힘) → 대표성 있는 사진에서 출발점을 다시 잼.
같은 코드 · 같은 지표 (aihub_eval.py, 신뢰도 0.25). 노이즈 = 짝지은 사진 단위 부트스트랩 2σ.
사용  python src/analysis/aihub_val3k_eval.py
출력  results/experiments/aihub_val3k_eval.json · 화면 표
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, CACHE, RESULTS  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
D = os.path.join(DATA, "aihub_full", "val3k")
E.LBL = os.path.join(D, "labels")
paths = sorted(os.path.join(D, "images", f) for f in os.listdir(os.path.join(D, "images")))

rows = {}
for k, w in P.MODELS_CMP.items():
    c = P.predict(w, paths, os.path.join(CACHE, "cache_aihubval3k_%s.json" % w))
    imgs = E.load_aihub(c)
    rows[k] = [E.per_image(im) for im in imgs]
    t = E.summarize(rows[k])
    print("%s (%d장) | " % (k, len(imgs)) + "  ".join("%s %.1f (사진 %d)" % (g, t[g]["사진유형찾기"], t[g]["사진수"]) for g in E.GROUPS),
          "| 정답 밖 예측 %.2f/장" % t["정답밖예측_장당"], flush=True)

b = E.boot(rows["R0-a"], n=300)
print("지금 모델 측정 흔들림 2σ:", {"%s" % g: round(b[(g, "사진유형찾기")], 1) for g in E.GROUPS})
pr = P.paired(rows["R0-a"], rows["P-A"], n=300)
print("\n사진 속 유형 찾기 (R0-a → P-A, 차이 ± 짝지은 2σ)")
for g in E.GROUPS:
    a, c, d, sd = pr[(g, "사진유형찾기")]; a2, c2, d2, sd2 = pr[(g, "손상IoU01")]
    print("  %-8s %5.1f → %5.1f (%+5.1f ±%4.1f)   손상 IoU0.1 %5.1f → %5.1f (%+5.1f ±%4.1f)" % (g, a, c, d, sd, a2, c2, d2, sd2))
json.dump({"%s|%s" % k: v for k, v in pr.items()}, open(os.path.join(RESULTS, "experiments", "aihub_val3k_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
