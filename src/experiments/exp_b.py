# -*- coding: utf-8 -*-
"""문제 B (손상 단위·경계) 후처리 개선 — 검증셋에서 고르고 테스트셋에서 한 번 잰다.

사용
    python src/experiments/exp_b.py <가중치 이름>
    예) python src/experiments/exp_b.py cardd_v8s_640_s42
    필요: data/cache/cache_val_640_<이름>.json, cache_test_640_<이름>.json (cache_preds.py)

[실행 전에 정한 것]
후보 (모두 학습 없음, 신뢰도 0.25 고정)
    병합  M0.5 · M0.3 · M0.1     같은 유형이 겹치면 하나로 합침 (지난 실험에서 쓴 방식)
    억제  S0.5 · S0.3 · S0.1     같은 유형이 겹치면 신뢰도 낮은 쪽을 버림 (마스크는 안 합침)
    억제X X0.5 · X0.3            유형 상관없이 겹치면 신뢰도 낮은 쪽을 버림 (dent 안의 scratch 겨냥)

목표   중복검출/장 ↓, 항목 수 불일치 ↓
제약   Baseline 대비 미탐률이 유의하게(짝지은 차이 > 2σ) 늘면 탈락
       Baseline 대비 mAP 가 유의하게 떨어지면 탈락
선택   제약을 통과한 후보 중 (중복검출/장 + 항목 수 불일치/100) 이 가장 작은 것.
       통과한 후보가 없으면 '개선 없음'으로 보고하고 테스트셋은 Baseline 만 잰다.
테스트  Baseline vs 선택 후보, 1회. 여기서 선택을 바꾸지 않는다.
"""
import json, os, sys, time
import evalkit as ek

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

TAG = sys.argv[1] if len(sys.argv) > 1 else "cardd_v8s_640_s42"
TAU = 0.25
CANDS = [("M0.5", dict(merge=0.5)), ("M0.3", dict(merge=0.3)), ("M0.1", dict(merge=0.1)),
         ("S0.5", dict(suppress=0.5)), ("S0.3", dict(suppress=0.3)), ("S0.1", dict(suppress=0.1)),
         ("X0.5", dict(suppress=0.5, cross=True)), ("X0.3", dict(suppress=0.3, cross=True))]
KEYS = ["미탐률", "작은손상_미탐률", "얇은손상_미탐률", "오분류율", "오탐_장당", "중복검출_장당",
        "항목수_불일치", "등급_불일치", "수리판정_불일치", "면적비_중앙값"]
HEAD = "  %-10s" % "설정" + "".join("%8s" % h for h in
        ["mAP", "미탐", "작은미탐", "얇은미탐", "오분류", "오탐/장", "중복/장", "항목≠", "등급≠", "수리≠", "면적비"])
LOG = []


def say(s=""):
    print(s); LOG.append(s); sys.stdout.flush()


def line(tag, s):
    return "  %-10s" % tag + "".join(("%8.3f" if k == "면적비_중앙값" else "%8.2f") % s[k] for k in ["mAP"] + KEYS)


def evaluate(cache, gt, **kw):
    out, res = ek.run_pipeline(cache, gt, tau=TAU, **kw)
    rows = ek.image_stats(out, gt); s = ek.summarize(rows)
    ev = ek.MapEval(gt, res); s["mAP"] = ev.mAP()
    return dict(rows=rows, s=s, ev=ev)


def signif(ref, cur, n_boot=200, n_map=40):
    d = ek.paired_bootstrap(ref["rows"], cur["rows"], n=n_boot)
    d["mAP"] = ek.paired_map_noise(ref["ev"], cur["ev"], n=n_map)
    return d


def marks(d):
    out = []
    for k in ["mAP"] + KEYS:
        mu_, sd = d[k]
        if sd > 0 and abs(mu_) > 2 * sd:
            out.append("%s%s(%+.2f)" % (k, "↑" if mu_ > 0 else "↓", mu_))
    return ", ".join(out) or "없음"


t0 = time.time()
# ── 검증셋 ────────────────────────────────────────────────
gt = ek.GT("val")
cache = json.load(open(os.path.join(CACHE, "cache_val_640_%s.json" % TAG)))
say("모델 %s · 검증셋 %d장 · 신뢰도 %.2f" % (TAG, len(gt.files), TAU))
base = evaluate(cache, gt)
noise = ek.bootstrap(base["rows"], n=300); noise["mAP"] = ek.map_noise(base["ev"], n=100)
say(HEAD); say(line("Baseline", base["s"])); say(line("노이즈σ", noise))
say("  (중복/장 σ %.3f · 항목≠ σ %.2f%%p · 미탐 σ %.2f%%p · mAP σ %.2f)"
    % (noise["중복검출_장당"], noise["항목수_불일치"], noise["미탐률"], noise["mAP"]))
say()
R = {}
for name, kw in CANDS:
    r = evaluate(cache, gt, **kw); d = signif(base, r)
    fail = []
    if d["미탐률"][1] > 0 and d["미탐률"][0] > 2 * d["미탐률"][1]: fail.append("미탐 증가")
    if d["mAP"][1] > 0 and -d["mAP"][0] > 2 * d["mAP"][1]: fail.append("mAP 하락")
    R[name] = dict(r=r, d=d, fail=fail, kw=kw)
    say(line(name, r["s"]))
    say("      유의한 변화: %s%s" % (marks(d), ("  -> 탈락: " + ", ".join(fail)) if fail else ""))
ok = [n for n in R if not R[n]["fail"]]
pick = min(ok, key=lambda n: R[n]["r"]["s"]["중복검출_장당"] + R[n]["r"]["s"]["항목수_불일치"] / 100) if ok else None
say(); say("  -> 선택: %s" % (pick or "없음 (모든 후보가 제약에서 탈락)"))

# ── 테스트셋 1회 ──────────────────────────────────────────
say(); say("=" * 110); say("테스트셋 — 1회 평가 (선택을 바꾸지 않음)"); say("=" * 110)
gtt = ek.GT("test")
ct = json.load(open(os.path.join(CACHE, "cache_test_640_%s.json" % TAG)))
tb = evaluate(ct, gtt)
say(HEAD); say(line("Baseline", tb["s"]))
test = dict(baseline=tb["s"], per_class_base=tb["ev"].per_class())
if pick:
    tp = evaluate(ct, gtt, **R[pick]["kw"]); dt = signif(tb, tp, n_boot=300, n_map=100)
    say(line(pick, tp["s"]))
    say("  유의한 변화 (짝지은 부트스트랩 2σ): %s" % marks(dt))
    test.update(pick=pick, result=tp["s"], per_class_pick=tp["ev"].per_class(),
                signif={k: list(v) for k, v in dt.items()})
    say(); say("  클래스별 Mask AP        Baseline    %s" % pick)
    for c in ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]:
        say("  %-20s %10.1f %10.1f" % (c, test["per_class_base"][c], test["per_class_pick"][c]))

json.dump(dict(tag=TAG, val=dict(baseline=base["s"], noise=noise,
                                 cands={n: dict(s=R[n]["r"]["s"], fail=R[n]["fail"],
                                                d={k: list(v) for k, v in R[n]["d"].items()}) for n in R},
                                 pick=pick), test=test),
          open(os.path.join(RESULTS_EXP, "exp_b_%s.json" % TAG), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
open(os.path.join(RESULTS_EXP, "exp_b_%s_log.txt" % TAG), "w", encoding="utf-8").write("\n".join(LOG))
say(); say("%.0f분 · 저장 results/experiments/exp_b_%s.json / _log.txt" % ((time.time() - t0) / 60, TAG))
