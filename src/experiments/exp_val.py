# -*- coding: utf-8 -*-
"""검증셋(810장)에서 개선 실험을 돌리고 설정을 고른다.

[실험 전에 정한 선택 기준]
  1순위 문제(경계·분리)  : 중복검출↓ · 항목 수 불일치↓ · 면적비→1.0 · 등급 불일치↓
  2순위 문제(작은·얇은)  : 작은 손상 미탐률↓ · 얇은 손상 미탐률↓
  제약                   : mAP 하락이 노이즈(2σ) 안이어야 함
  인정 기준              : 짝지은 차이가 2σ 를 넘을 때만 '개선'으로 본다

Baseline = 팀 평가와 같은 설정 (imgsz 640 · 신뢰도 0.25 · 후처리 없음)
"""
import json, os, sys, time
import numpy as np
import evalkit as ek

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
LOG = []
def say(s=""):
    print(s); LOG.append(s); sys.stdout.flush()

t_all = time.time()
gt = ek.GT("val")
say("검증셋 %d장 · 정답 %d건" % (len(gt.files), sum(len(v) for v in gt.items.values())))

caches = {}
for sz in (640, 1024, 1280):
    p = os.path.join(CACHE, "cache_val_%d.json" % sz)
    if os.path.exists(p):
        caches[sz] = json.load(open(p))
say("사용 가능한 예측: imgsz %s" % sorted(caches))

KEYS = ["미탐률", "작은손상_미탐률", "얇은손상_미탐률", "오분류율", "오탐_장당", "중복검출_장당",
        "항목수_불일치", "등급_불일치", "수리판정_불일치", "면적비_중앙값"]

def evaluate(sz, tau=0.25, merge=None, dilate=0, want_map=True):
    t0 = time.time()
    out, res = ek.run_pipeline(caches[sz], gt, tau=tau, merge=merge, dilate=dilate, need_rle=want_map)
    rows = ek.image_stats(out, gt)
    s = ek.summarize(rows)
    ev = ek.MapEval(gt, res) if want_map else None
    if ev is not None:
        s["mAP"] = ev.mAP()
    return dict(rows=rows, s=s, ev=ev, sec=time.time() - t0)

def line(tag, s, base=None):
    cells = []
    for k in ["mAP"] + KEYS:
        v = s.get(k)
        if v is None: cells.append("%8s" % "-"); continue
        cells.append("%8.3f" % v if k == "면적비_중앙값" else "%8.2f" % v)
    return "  %-26s" % tag + "".join(cells)

HEAD = "  %-26s" % "설정" + "".join("%8s" % h for h in
        ["mAP", "미탐", "작은미탐", "얇은미탐", "오분류", "오탐/장", "중복/장", "항목≠", "등급≠", "수리≠", "면적비"])

# ── 0. Baseline 과 노이즈 ─────────────────────────────────
say(); say("=" * 120); say("0. Baseline 과 측정 노이즈"); say("=" * 120)
base = evaluate(640, tau=0.25)
std = evaluate(640, tau=0.01)       # 표준 mAP (낮은 신뢰도까지 포함)
say("  표준 mAP (신뢰도 0.01 까지 포함, 팀 평가 방식에 가까움): %.2f" % std["s"]["mAP"])
say(HEAD); say(line("Baseline 640 / 0.25", base["s"]))
noise = ek.bootstrap(base["rows"], n=300)
# mAP 노이즈: 절반 분할
noise["mAP"] = ek.map_noise(base["ev"], n=100)
say(line("  노이즈 σ (부트스트랩)", noise))
say("  -> 아래 실험에서 차이가 짝지은 2σ 를 넘어야 개선으로 인정")

results = {"baseline": base["s"], "noise": noise, "std_map_640": std["s"]["mAP"]}

def compare(tag, cur, ref=base, with_map=True):
    d = ek.paired_bootstrap(ref["rows"], cur["rows"], n=200)
    marks = []
    for k in KEYS:
        mu_, sd = d[k]
        if sd > 0 and abs(mu_) > 2 * sd:
            better = (mu_ > 0) if k == "면적비_중앙값" and ref["s"][k] < 1 else (mu_ < 0)
            marks.append("%s%s" % (k, "↓" if mu_ < 0 else "↑") + ("✓" if better else "✗"))
    if with_map and cur.get("ev") is not None and ref.get("ev") is not None:
        mu_, sd = ek.paired_map_noise(ref["ev"], cur["ev"], n=40)
        if sd > 0 and abs(mu_) > 2 * sd:
            marks.append("mAP%s%s" % ("↑" if mu_ > 0 else "↓", "✓" if mu_ > 0 else "✗"))
    return marks

# ── E1. 입력 해상도 ───────────────────────────────────────
say(); say("=" * 120); say("E1. 입력 해상도 — 작은 손상 미탐을 겨냥"); say("=" * 120)
say(HEAD)
say(line("640 (Baseline)", base["s"]))
E1 = {640: base}
for sz in (1024, 1280):
    if sz not in caches: continue
    r = evaluate(sz, tau=0.25)
    E1[sz] = r
    say(line("%d" % sz, r["s"]))
    say("      유의한 변화: %s" % (", ".join(compare(str(sz), r)) or "없음"))
for sz in (1024, 1280):
    if sz in caches:
        results["std_map_%d" % sz] = evaluate(sz, tau=0.01)["s"]["mAP"]
say("  표준 mAP: " + " · ".join("%d=%.2f" % (sz, results.get("std_map_%d" % sz, float("nan")))
                                 for sz in (640, 1024, 1280) if "std_map_%d" % sz in results))
# 작은·얇은 미탐률이 가장 낮고 mAP 가 떨어지지 않은 해상도
cand = [sz for sz in E1 if E1[sz]["s"]["mAP"] >= base["s"]["mAP"] - 2 * noise["mAP"]]
best_sz = min(cand, key=lambda s: E1[s]["s"]["작은손상_미탐률"] + E1[s]["s"]["얇은손상_미탐률"])
say("  -> 선택 해상도: %d" % best_sz)
results["E1"] = {sz: E1[sz]["s"] for sz in E1}; results["best_sz"] = best_sz

# ── E2. 신뢰도 임계값 ─────────────────────────────────────
say(); say("=" * 120); say("E2. 신뢰도 임계값 — 미탐과 오탐의 교환 (해상도 %d)" % best_sz); say("=" * 120)
say(HEAD)
E2 = {}
for tau in (0.10, 0.15, 0.20, 0.25, 0.35, 0.50):
    r = evaluate(best_sz, tau=tau)
    E2[tau] = r
    say(line("신뢰도 %.2f" % tau, r["s"]))
results["E2"] = {str(t): E2[t]["s"] for t in E2}
# [규칙 변경 — 검증셋 1차 결과를 보고 결정, 테스트셋은 보지 않음]
# 처음 규칙(항목+등급 불일치 최소)은 0.35 를 골랐으나 미탐률을 34%->38% 로 올려
# 2순위 목표와 정면으로 충돌했다. 신뢰도는 개선이 아니라 미탐<->오탐 교환이므로
# Baseline 값(0.25)에 고정하고, 곡선은 별도 결과로 보고한다.
best_tau = 0.25
say("  -> 신뢰도는 개선이 아니라 교환 관계. Baseline 값 0.25 에 고정하고 곡선만 보고")
results["best_tau"] = best_tau

# ── E3. 같은 유형 병합 ────────────────────────────────────
say(); say("=" * 120); say("E3. 같은 유형 병합 — 중복 검출을 겨냥 (해상도 %d · 신뢰도 %.2f)" % (best_sz, best_tau)); say("=" * 120)
say(HEAD)
ref3 = E2[best_tau]
say(line("병합 없음", ref3["s"]))
E3 = {None: ref3}
for mg in (0.5, 0.3, 0.1):
    r = evaluate(best_sz, tau=best_tau, merge=mg)
    E3[mg] = r
    say(line("겹침 %.1f 이상이면 병합" % mg, r["s"]))
    say("      유의한 변화(병합 없음 대비): %s" % (", ".join(compare("m", r, ref=ref3)) or "없음"))
best_mg = min(E3, key=lambda m: E3[m]["s"]["중복검출_장당"] + E3[m]["s"]["항목수_불일치"] / 100
              if E3[m]["s"]["mAP"] >= ref3["s"]["mAP"] - 2 * noise["mAP"] else 1e9)
say("  -> 선택 병합 기준: %s" % best_mg)
results["E3"] = {str(m): E3[m]["s"] for m in E3}; results["best_merge"] = best_mg

# ── E4. 마스크 팽창 ───────────────────────────────────────
say(); say("=" * 120); say("E4. 마스크 팽창 — 지난 면적 0.70배는 계산 오류였음. 팽창이 불필요한지 확인"); say("=" * 120)
say(HEAD)
ref4 = E3[best_mg]
say(line("팽창 없음", ref4["s"]))
E4 = {0: ref4}
for dl in (3, 6, 10, 15, 20):
    r = evaluate(best_sz, tau=best_tau, merge=best_mg, dilate=dl)
    E4[dl] = r
    say(line("%d 화소 팽창" % dl, r["s"]))
best_dl = min(E4, key=lambda d: abs(E4[d]["s"]["면적비_중앙값"] - 1.0)
              if E4[d]["s"]["mAP"] >= ref4["s"]["mAP"] - 2 * noise["mAP"] else 1e9)
say("  -> 선택 팽창: %d 화소 (면적비가 1.0 에 가장 가깝고 mAP 가 노이즈 이상 떨어지지 않은 값)" % best_dl)
results["E4"] = {str(d): E4[d]["s"] for d in E4}; results["best_dilate"] = best_dl

# ── 최종 설정 vs Baseline (검증셋) ────────────────────────
say(); say("=" * 120); say("최종 설정 vs Baseline — 검증셋"); say("=" * 120)
final = E4[best_dl]
say("  최종 = 해상도 %d · 신뢰도 %.2f · 병합 %s · 팽창 %d화소" % (best_sz, best_tau, best_mg, best_dl))
say(HEAD)
say(line("Baseline", base["s"])); say(line("최종", final["s"]))
say("  유의한 변화: %s" % (", ".join(compare("final", final)) or "없음"))
results["final_cfg"] = dict(imgsz=best_sz, tau=best_tau, merge=best_mg, dilate=best_dl)
results["final_val"] = final["s"]

json.dump(results, open(os.path.join(RESULTS_EXP, "exp_val_results.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
open(os.path.join(RESULTS_EXP, "exp_val_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
say(); say("총 %.0f분 · 저장 exp_val_results.json / exp_val_log.txt" % ((time.time() - t_all) / 60))
