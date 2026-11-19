# -*- coding: utf-8 -*-
"""테스트셋 374장 — 최종 1회 평가.

검증셋에서 고른 설정을 그대로 가져와 한 번만 잰다. 여기서 선택을 바꾸지 않는다.
실행 전에 정한 비교 (단계별 기여를 보이기 위한 것이며, 이 결과로 선택하지 않는다):
    ① Baseline        640  · 신뢰도 0.25 · 후처리 없음      (팀 평가와 같은 해상도)
    ② + 해상도        1024 · 신뢰도 0.25                    (2순위: 작은 손상 미탐)
    ③ + 병합 (최종)   1024 · 신뢰도 0.25 · 같은 유형 병합   (1순위: 중복·항목 수·등급)
"""
import json, os, sys
import evalkit as ek

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
R = json.load(open(os.path.join(RESULTS_EXP, "exp_val_results.json"), encoding="utf-8"))
cfg = R["final_cfg"]
mg = None if cfg["merge"] in (None, "None") else float(cfg["merge"])
sz, tau, dl = int(cfg["imgsz"]), float(cfg["tau"]), int(cfg["dilate"])

LOG = []
def say(s=""):
    print(s); LOG.append(s); sys.stdout.flush()

gt = ek.GT("test")
say("테스트셋 %d장 · 정답 %d건 — 최종 1회 평가" % (len(gt.files), sum(len(v) for v in gt.items.values())))
say("검증셋에서 고른 최종 설정: 해상도 %d · 신뢰도 %.2f · 병합 %s · 팽창 %d화소" % (sz, tau, mg, dl))
cache = {s: json.load(open(os.path.join(CACHE, "cache_test_%d.json" % s))) for s in (640, sz)}

KEYS = ["미탐률", "작은손상_미탐률", "얇은손상_미탐률", "오분류율", "오탐_장당", "중복검출_장당",
        "항목수_불일치", "등급_불일치", "수리판정_불일치", "면적비_중앙값"]

def ev(s, **kw):
    out, res = ek.run_pipeline(cache[s], gt, **kw)
    rows = ek.image_stats(out, gt); r = ek.summarize(rows)
    e = ek.MapEval(gt, res); r["mAP"] = e.mAP()
    return dict(rows=rows, s=r, ev=e)

say(); say("표준 mAP (신뢰도 0.01 까지, 후처리 없음) — 팀 Baseline 55.9 (Ultralytics, 640) 과 비교용")
std = {s: ev(s, tau=0.01)["s"]["mAP"] for s in (640, sz)}
for s in std: say("  %d : %.2f" % (s, std[s]))

C = {"① Baseline": ev(640, tau=0.25),
     "② + 해상도": ev(sz, tau=tau),
     "③ + 병합 (최종)": ev(sz, tau=tau, merge=mg, dilate=dl)}
base = C["① Baseline"]

say(); say("=" * 112)
say("  %-18s" % "지표" + "".join("%16s" % k for k in C) + "     ②-①        ③-①")
say("-" * 112)
sig = {}
for name in ["② + 해상도", "③ + 병합 (최종)"]:
    sig[name] = ek.paired_bootstrap(base["rows"], C[name]["rows"], n=300)
    sig[name]["mAP"] = ek.paired_map_noise(base["ev"], C[name]["ev"], n=100)
for k in ["mAP"] + KEYS:
    vals = [C[n]["s"][k] for n in C]
    fmt = "%16.3f" if k == "면적비_중앙값" else "%16.2f"
    cells = "".join(fmt % v for v in vals)
    marks = []
    for name in ["② + 해상도", "③ + 병합 (최종)"]:
        mu_, sd = sig[name][k]
        d = C[name]["s"][k] - base["s"][k]
        if sd > 0 and abs(mu_) > 2 * sd:
            if k == "mAP": good = mu_ > 0
            elif k == "면적비_중앙값": good = abs(C[name]["s"][k] - 1) < abs(base["s"][k] - 1)
            else: good = mu_ < 0
            marks.append("%+7.2f%s" % (d, "✓" if good else "✗"))
        else:
            marks.append("%+7.2f " % d)
    say("  %-18s%s   %s   %s" % (k, cells, marks[0], marks[1]))
say("=" * 112)
say("  ✓ 개선 / ✗ 악화 — 짝지은 부트스트랩 차이가 2σ 를 넘은 것만 표시. 표시 없으면 노이즈 이내")

say(); say("클래스별 Mask AP")
pc = {n: C[n]["ev"].per_class() for n in C}
say("  %-16s" % "" + "".join("%16s" % n for n in C))
for c in ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]:
    say("  %-16s" % c + "".join("%16.1f" % pc[n][c] for n in C))

json.dump(dict(cfg=cfg, std_map=std, results={n: C[n]["s"] for n in C},
               per_class=pc, signif={n: {k: list(v) for k, v in sig[n].items()} for n in sig}),
          open(os.path.join(RESULTS_EXP, "exp_test_results.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
open(os.path.join(RESULTS_EXP, "exp_test_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
say(); say("저장: exp_test_results.json / exp_test_log.txt")
