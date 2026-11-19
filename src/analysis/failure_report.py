# -*- coding: utf-8 -*-
"""실패 원인 분석 결과를 보고서로 정리한다."""
import json, os, sys, collections
import numpy as np
import pandas as pd

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "yolov8s"
d = json.load(open(os.path.join(RESULTS, "failure_%s.json" % MODEL), encoding="utf-8"))
G = pd.DataFrame(d["gt"]); F = pd.DataFrame(d["fp"]); M = pd.DataFrame(d["mc"])
HARD = ["dent", "scratch", "crack"]
S_TH = 128 ** 2

L = []
def w(s=""): L.append(s)
def rule(c="=", n=78): w(c * n)

rule(); w("실패 원인 분석 — CarDD 공식 테스트셋 374장 · %s" % MODEL); rule()
w()
w("결과 유형(미탐·오분류·오탐)은 앞서 세었다. 이 문서는 각 결과의 '원인'을 본다.")
w("놓친 것만 보는 대신 정답 전체를 재고 '찾은 것'과 비교했다. 그래야 무엇이")
w("미탐을 가르는지 알 수 있다.")
w()
w("  정답 %d건 (찾음 %d · 놓침 %d) · 오탐 %d건 · 오분류 %d건"
  % (len(G), int(G.found.sum()), int((~G.found).sum()), len(F), len(M)))
w()

# ── 1. 미탐: 찾은 것 vs 놓친 것 ────────────────────────────
rule()
w("1. 미탐의 원인 — 찾은 정답과 놓친 정답은 무엇이 다른가")
rule()
w()
found, miss = G[G.found], G[~G.found]
def cmp(col, label, fmt="%.3f", tf=None):
    a = found[col].dropna(); b = miss[col].dropna()
    if tf: a, b = tf(a), tf(b)
    if len(a) == 0 or len(b) == 0: return
    w(("  %-22s 찾음 " + fmt + "   놓침 " + fmt + "   비 %.2f")
      % (label, a.median(), b.median(), (b.median() / a.median()) if a.median() else float("nan")))

w("  [중앙값 비교]")
cmp("area", "정답 면적(화소)", "%9.0f")
cmp("compact", "원형도(1=원형)", "%9.3f")
w("  %-22s 찾음 %9.3f   놓침 %9.3f   비 %.2f"
  % ("경계 대비(상대)",
     (found.grad / found.img_grad).median(), (miss.grad / miss.img_grad).median(),
     (miss.grad / miss.img_grad).median() / (found.grad / found.img_grad).median()))
w("  %-22s 찾음 %9.1f%%  놓침 %9.1f%%" % ("다른 손상과 겹침", found.overlap.mean()*100, miss.overlap.mean()*100))
w("  %-22s 찾음 %9.1f   놓침 %9.1f" % ("한 사진의 손상 수", found.n_gt.median(), miss.n_gt.median()))
w()

w("  [원인별 미탐률] — 조건에 해당하는 정답 중 몇 %를 놓쳤나")
w()
w("     %-28s %7s %7s %9s" % ("조건", "해당", "놓침", "미탐률"))
w("     " + "-" * 56)
rel = G.grad / G.img_grad
conds = [
    ("작은 크기 (< 128²)",          G.area < S_TH),
    ("중간~큰 크기 (≥ 128²)",       G.area >= S_TH),
    ("얇고 긴 형태 (원형도<0.25)",   G.compact < 0.25),
    ("뭉툭한 형태 (원형도≥0.25)",    G.compact >= 0.25),
    ("경계 흐림 (대비 하위 25%)",    rel < rel.quantile(.25)),
    ("경계 뚜렷 (대비 상위 25%)",    rel > rel.quantile(.75)),
    ("다른 손상과 겹침",             G.overlap),
    ("겹치지 않음",                  ~G.overlap),
]
rows = []
for lab, msk in conds:
    sub = G[msk.fillna(False)]
    if len(sub) == 0: continue
    r = (~sub.found).mean() * 100
    rows.append((lab, len(sub), int((~sub.found).sum()), r))
    w("     %-28s %7d %7d %8.1f%%" % (lab, len(sub), int((~sub.found).sum()), r))
base = (~G.found).mean() * 100
w("     %-28s %7d %7d %8.1f%%" % ("전체", len(G), int((~G.found).sum()), base))
w()
strong = sorted([r for r in rows if r[1] >= 40], key=lambda r: -r[3])[:3]
w("  가장 미탐률이 높은 조건 (표본 40건 이상)")
for lab, n, k, r in strong:
    w("     %-28s %5.1f%%   (전체 %.1f%% 대비 %+.1f%%p)" % (lab, r, base, r - base))
w()

# ── 2. 어려운 세 클래스 ───────────────────────────────────
rule()
w("2. dent · scratch · crack 에서만 다시 보면")
rule()
w()
H = G[G.cls.isin(HARD)]
w("  대상 %d건 (전체 정답의 %.1f%%) · 놓침 %d건 (%.1f%%)"
  % (len(H), len(H)/len(G)*100, int((~H.found).sum()), (~H.found).mean()*100))
w()
w("     %-28s %7s %7s %9s" % ("조건", "해당", "놓침", "미탐률"))
w("     " + "-" * 56)
relH = H.grad / H.img_grad
for lab, msk in [("작은 크기 (< 128²)", H.area < S_TH),
                 ("얇고 긴 형태 (원형도<0.25)", H.compact < 0.25),
                 ("경계 흐림 (대비 하위 25%)", relH < relH.quantile(.25)),
                 ("다른 손상과 겹침", H.overlap)]:
    sub = H[msk.fillna(False)]
    if len(sub) == 0: continue
    w("     %-28s %7d %7d %8.1f%%" % (lab, len(sub), int((~sub.found).sum()), (~sub.found).mean()*100))
w("     %-28s %7d %7d %8.1f%%" % ("어려운 세 클래스 전체", len(H), int((~H.found).sum()), (~H.found).mean()*100))
w()
w("  클래스별")
w("     %-14s %7s %7s %9s %10s %10s" % ("", "정답", "놓침", "미탐률", "중앙 면적", "중앙 원형도"))
for c in HARD + ["glass shatter", "lamp broken", "tire flat"]:
    s = G[G.cls == c]
    if len(s) == 0: continue
    w("     %-14s %7d %7d %8.1f%% %10.0f %10.3f"
      % (c, len(s), int((~s.found).sum()), (~s.found).mean()*100,
         s.area.median(), s.compact.median()))
w()

# ── 3. 오탐의 원인 ────────────────────────────────────────
rule()
w("3. 오탐의 원인 — 362건이 모두 헛것인가")
rule()
w()
def bucket(r):
    if r.best_iou >= 0.1 and not r.near_used: return "경계 어긋남"
    if r.best_iou >= 0.1 and r.near_used:     return "중복 검출"
    if r.best_iou > 0:                        return "살짝 겹침"
    return "완전 오검출"
F["원인"] = F.apply(bucket, axis=1)
vc = F["원인"].value_counts()
w("  %-16s %7s %8s   설명" % ("분류", "건수", "비율"))
w("  " + "-" * 74)
EXP = {"경계 어긋남": "정답과 IoU 0.1~0.5 — 찾긴 했으나 경계가 어긋나 매칭 실패",
       "중복 검출": "이미 매칭된 정답과 겹침 — 하나를 여럿으로 쪼갬",
       "살짝 겹침": "IoU 0.1 미만이나 0은 아님",
       "완전 오검출": "어떤 정답과도 겹치지 않음"}
for k, v in vc.items():
    w("  %-16s %7d %7.1f%%   %s" % (k, v, v/len(F)*100, EXP.get(k, "")))
w()
real = int(vc.get("완전 오검출", 0))
w("  [관찰] 실제로 아무 근거 없이 만들어낸 것은 %d건(%.1f%%)이다."
  % (real, real/len(F)*100))
w("         나머지 %.1f%%는 정답 근처에서 발생했다. 경계가 어긋나 매칭에 실패했거나"
  % (100 - real/len(F)*100))
w("         하나의 손상을 여러 개로 쪼갠 경우다. '없는 것을 만든다'와는 성격이 다르다.")
w()
w("  클래스별 오탐")
w("     %-16s %7s %9s" % ("", "건수", "완전 오검출"))
for c in ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]:
    s = F[F.cls == c]
    if len(s) == 0: continue
    w("     %-16s %7d %8d" % (c, len(s), int((s["원인"] == "완전 오검출").sum())))
w()

# ── 4. 반사광 가설 ────────────────────────────────────────
rule()
w("4. 반사광 가설 검증 — 밝고 채도 낮은 곳에서 오탐이 나는가")
rule()
w()
ff = F.dropna(subset=["v", "s"])
w("  오탐 영역과 사진 전체의 밝기·채도 비교 (중앙값)")
w("     밝기(V)   오탐 영역 %6.1f   사진 전체 %6.1f   차이 %+.1f"
  % (ff.v.median(), ff.img_v.median(), ff.v.median() - ff.img_v.median()))
w("     채도(S)   오탐 영역 %6.1f   사진 전체 %6.1f   차이 %+.1f"
  % (ff.s.median(), ff.img_s.median(), ff.s.median() - ff.img_s.median()))
w()
bright = (ff.v > ff.img_v) & (ff.s < ff.img_s)
w("  '사진보다 밝고 채도가 낮은' 오탐: %d / %d (%.1f%%)"
  % (int(bright.sum()), len(ff), bright.mean()*100))
w()
w("  차량 색상별 오탐 밀도 — 사진 한 장당 오탐 수")
w("     %-12s %8s %8s %10s" % ("색상", "사진수", "오탐", "장당"))
nimg = G.groupby("color").file.nunique()
nfp = F.groupby("color").size()
tab = pd.DataFrame({"사진": nimg, "오탐": nfp}).fillna(0)
tab["장당"] = tab["오탐"] / tab["사진"]
for c, r in tab[tab["사진"] >= 15].sort_values("장당", ascending=False).iterrows():
    w("     %-12s %8d %8d %10.2f" % (c, r["사진"], r["오탐"], r["장당"]))
w()
w("  [해석] 은색·흰색처럼 반사가 강한 색에서 장당 오탐이 뚜렷하게 높지 않다면")
w("         반사광은 주된 원인이 아니며, 다른 설명을 찾아야 한다.")
w()

# ── 5. 오분류 ─────────────────────────────────────────────
rule()
w("5. 오분류 21건 — 무엇과 무엇을 헷갈리는가")
rule()
w()
if len(M):
    cm = M.groupby(["gt", "pred"]).size().sort_values(ascending=False)
    w("     %-16s %-16s %6s" % ("정답", "예측", "건수"))
    for (a, b), n in cm.items():
        w("     %-16s %-16s %6d" % (a, b, n))
    w()
    w("  전체 정답 785건의 %.1f%%. 미탐 %d건·오탐 %d건에 비하면 규모가 작다."
      % (len(M)/len(G)*100, int((~G.found).sum()), len(F)))
w()

# ── 6. 결론 ───────────────────────────────────────────────
rule()
w("6. 개선 후보 선정")
rule()
w()
w("  규모 기준")
w("     오탐 %d건 > 미탐 %d건 > 오분류 %d건" % (len(F), int((~G.found).sum()), len(M)))
w()
w("  다만 오탐 %d건 중 %d건(%.0f%%)은 정답 근처에서 발생한 경계·분리 문제이고,"
  % (len(F), len(F) - real, (len(F)-real)/len(F)*100))
w("  완전한 오검출은 %d건이다. 경계·분리 문제는 항목 수 오차와 원인이 같다." % real)
w()
w("  따라서 우선순위 후보")
w("     1순위  경계·분리    — 오탐의 %.0f%%, 항목 수 48.7%% 불일치가"
  % ((len(F)-real)/len(F)*100))
w("            모두 같은 원인에서 나온다")
w("     2순위  미탐        — %d건. 다만 개선은 모델 성능 문제라 효과를 먼저 재야 한다"
  % int((~G.found).sum()))
w("     제외   오분류      — %d건(%.1f%%). 규모가 작아 고쳐도 표에서 보이지 않는다"
  % (len(M), len(M)/len(G)*100))
w()

txt = "\n".join(L)
p = os.path.join(REPORTS, "실패원인_분석_%s.txt" % MODEL)
open(p, "w", encoding="utf-8").write(txt)
print(txt)
print(); print("저장:", p)
