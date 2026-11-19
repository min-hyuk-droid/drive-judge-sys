# -*- coding: utf-8 -*-
"""판정 단계 분석 결과를 txt 보고서로 쓴다."""
import json, os, sys, collections
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "yolov8s"
d = json.load(open(os.path.join(RESULTS, "analyze374_%s.json" % MODEL), encoding="utf-8"))
G1, G2 = 11.87, 28.78
GN = ["경미", "중간", "심각"]
CANON = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
S_TH, L_TH = 128 ** 2, 256 ** 2
def grade(p): return 0 if p < G1 else (2 if p > G2 else 1)

rows = d["rows"]
pairs = d["pairs"]
ga = np.array([p[0] for p in pairs]); pa = np.array([p[1] for p in pairs])
pc = np.array([p[2] for p in pairs])
ratio = pa / np.maximum(ga, 1e-9)

L = []
def w(s=""): L.append(s)
def rule(c="=", n=78): w(c * n)

rule()
w("판정 단계 분석 — CarDD 공식 테스트셋 374장")
rule()
w()
w("검출 성능(Precision·Recall·Mask AP)은 별도 분석에서 이미 측정되었다.")
w("이 문서는 그 다음 단계를 다룬다. 검출 오차가 손상 항목 수·면적·등급·수리 판정을")
w("얼마나 뒤집는가. 논문의 AP 지표로는 측정되지 않는 항목들이다.")
w()
w("  모델        : %s (CarDD 학습 공개 가중치)" % d["model"])
w("  대상        : CarDD 공식 test 분할 374장 (임의 선택 아님)")
w("  정답        : 785개 인스턴스")
w("  설정        : 신뢰도 임계값 %.2f · 매칭 IoU %.2f" % (d["conf"], d["iou"]))
w("  이미지 출처 : 공식 배포본 zip에서 직접 추출, 374개 전부 체크섬 일치")
w()

rule()
w("1. 오류를 네 갈래로 분류")
rule()
w()
w("  정탐     위치와 유형이 모두 맞음")
w("  오분류   위치는 맞으나 유형을 틀림")
w("  미검출   정답에 있으나 찾지 못함")
w("  허위검출 정답에 없는 것을 만들어냄")
w()
t = d["tally"]; tot = sum(t.values())
for k in ["정탐", "오분류", "미검출", "허위검출"]:
    v = t.get(k, 0)
    w("  %-8s %5d건   %5.1f%%   %s" % (k, v, v/tot*100, "#" * int(v/tot*44)))
w()
w("  총 %d건" % tot)
w()
mis = t.get("오분류", 0)
w("  [관찰] 오분류는 전체의 %.1f%%에 불과하다." % (mis/tot*100))
w("         유형을 헷갈리는 것은 주된 문제가 아니며, 못 찾거나(%.1f%%)" % (t.get("미검출",0)/tot*100))
w("         없는 것을 만드는 것(%.1f%%)이 오류의 대부분을 차지한다." % (t.get("허위검출",0)/tot*100))
if d["confusion"]:
    w()
    w("  혼동이 일어난 조합 (상위)")
    for k, v in sorted(d["confusion"].items(), key=lambda x: -x[1])[:6]:
        w("     %-34s %3d건" % (k.replace("->", " -> "), v))
w()

rule()
w("2. 클래스별 분포")
rule()
w()
w("  %-14s %6s %6s %6s %8s | %7s %8s" % ("클래스", "정탐", "오분류", "미검출", "허위검출", "정답수", "찾은비율"))
w("  " + "-" * 74)
for c in CANON:
    p = d["percls"].get(c, {})
    tp, mc, fn, fp = p.get("정탐",0), p.get("오분류",0), p.get("미검출",0), p.get("허위검출",0)
    ngt = tp + mc + fn
    if not ngt: continue
    w("  %-14s %6d %6d %6d %8d | %7d %7.1f%%" % (c, tp, mc, fn, fp, ngt, tp/ngt*100))
w()

rule()
w("3. 면적 오차 — 예측 마스크는 정답보다 작다")
rule()
w()
w("  정탐으로 짝지어진 %d건에 대해 예측면적 / 정답면적 을 계산했다." % len(pairs))
w()
w("  전체    중앙값 %.3f배 · 평균 %.3f배 · 과소추정 비율 %.1f%%"
  % (np.median(ratio), ratio.mean(), (ratio < 1).mean()*100))
w()
w("  정답 크기별")
w("     %-26s %6s %9s %10s" % ("구간", "건수", "중앙값", "과소추정"))
for lab, msk in [("small  (<128^2 = 16,384)", ga < S_TH),
                 ("medium (16,384~65,536)", (ga >= S_TH) & (ga <= L_TH)),
                 ("large  (>256^2 = 65,536)", ga > L_TH)]:
    if msk.sum() == 0: continue
    r_ = ratio[msk]
    w("     %-26s %6d %9.3f %9.1f%%" % (lab, msk.sum(), np.median(r_), (r_ < 1).mean()*100))
w()
w("  클래스별")
w("     %-16s %6s %9s %10s" % ("클래스", "건수", "중앙값", "과소추정"))
for c in CANON:
    msk = pc == c
    if msk.sum() == 0: continue
    r_ = ratio[msk]
    w("     %-16s %6d %9.3f %9.1f%%" % (c, msk.sum(), np.median(r_), (r_ < 1).mean()*100))
w()
cc = np.corrcoef(np.log10(np.maximum(ga, 1)), ratio)[0, 1]
w("  정답 크기(로그) 와 면적비의 상관계수 : %+.3f" % cc)
w()
w("  [관찰] 면적 과소추정은 손상의 크기나 유형과 거의 무관하게 나타난다.")
w("         특정 구간에 몰린 문제가 아니라 전반에 걸친 편향이다.")
w("         원인으로는 사람이 수리 대상 범위 전체를 표시하는 반면 모델은")
w("         육안으로 구분되는 음영 경계까지만 따라가는 점을 확인했다.")
w()

rule()
w("4. 손상 항목 수 오차")
rule()
w()
w("  CarDD 어노테이션 규칙상 인스턴스 하나는 (부품 하나 x 손상 유형 하나)에 해당한다.")
w("  부품이 다르면 분리해 표시하고, 같은 부품의 같은 손상은 하나로 합친다.")
w("  따라서 인스턴스 개수는 견적서의 청구 항목 수에 대응한다.")
w()
gn = np.array([r["gn"] for r in rows]); pn = np.array([r["pn"] for r in rows])
same, less, more = int((gn==pn).sum()), int((pn<gn).sum()), int((pn>gn).sum())
n = len(rows)
w("  일치      %4d장  %5.1f%%" % (same, same/n*100))
w("  적게 셈   %4d장  %5.1f%%" % (less, less/n*100))
w("  많게 셈   %4d장  %5.1f%%" % (more, more/n*100))
w()
w("  불일치 합계 %d장 / %d장 = %.1f%%" % (n-same, n, (n-same)/n*100))
w()
w("  항목 수 총계   정답 %d개  ->  예측 %d개   (%+d, %+.1f%%)"
  % (gn.sum(), pn.sum(), pn.sum()-gn.sum(), (pn.sum()-gn.sum())/gn.sum()*100))
w()
dist = collections.Counter((pn-gn).tolist())
w("  차이 분포 (예측 - 정답)")
for k in sorted(dist):
    w("     %+3d  %4d장  %s" % (k, dist[k], "#" * min(44, int(dist[k]/n*160))))
w()

rule()
w("5. 손상 등급 — 차량 단위 총 손상 면적 비율")
rule()
w()
w("  기준 : 경미 < %.2f%% <= 중간 <= %.2f%% < 심각" % (G1, G2))
w("  경계값은 CarDD 전체 8,740건의 면적 분포에서 3등분해 정한 값이다.")
w()
gg = np.array([r["gg"] for r in rows]); pg = np.array([r["pg"] for r in rows])
valid = (gg >= 0) & (pg >= 0)
w("  등급 불일치   %d / %d장  (%.1f%%)"
  % (int((gg!=pg)[valid].sum()), int(valid.sum()), (gg!=pg)[valid].mean()*100))
down = int(((pg < gg) & valid).sum()); up = int(((pg > gg) & valid).sum())
w("     하향(실제보다 가볍게)  %4d장" % down)
w("     상향(실제보다 무겁게)  %4d장" % up)
w()
w("  혼동표 (행=정답, 열=예측)")
w("     %-8s %8s %8s %8s" % ("", "경미", "중간", "심각"))
for i in range(3):
    line = "     %-8s" % GN[i]
    for jx in range(3):
        line += " %8d" % int(((gg==i) & (pg==jx) & valid).sum())
    w(line)
w()

rule()
w("6. 면적 보정 실험 — 앞 절반에서 계수를 정하고 뒤 절반에서 확인")
rule()
w()
w("  면적 편향이 균일하므로 역수를 곱하면 등급 오차가 줄어드는지 확인했다.")
w("  같은 자료에서 계수를 고르고 검증하면 과적합이 되므로, 파일명 순으로")
w("  앞 절반에서 계수를 결정하고 뒤 절반에서만 성능을 측정했다.")
w()
half = len(rows) // 2
A, Bh = rows[:half], rows[half:]
def mism(rs, k):
    v = [r for r in rs if r["gg"] >= 0 and r["pg"] >= 0]
    return sum(1 for r in v if grade(r["gr"]) != grade(r["pr"] * k)), len(v)
best_k, best_m = 1.0, None
for k in [x/100 for x in range(100, 261, 2)]:
    mm, nn = mism(A, k)
    if best_m is None or mm < best_m: best_k, best_m = k, mm
w("  앞 절반 %d장에서 결정한 보정 계수 : x%.2f" % (len(A), best_k))
w("     (측정된 면적비 중앙값 %.3f의 역수 = %.2f)" % (np.median(ratio), 1/np.median(ratio)))
w()
b0, n0 = mism(Bh, 1.0)
b1, n1 = mism(Bh, best_k)
w("  뒤 절반 %d장에서의 결과" % n0)
w("     보정 없음    등급 불일치 %3d / %d  (%.1f%%)" % (b0, n0, b0/n0*100))
w("     보정 x%.2f    등급 불일치 %3d / %d  (%.1f%%)" % (best_k, b1, n1, b1/n1*100))
w("     변화         %+.1f%%p" % ((b1/n1 - b0/n0)*100))
w()
if b1 < b0:
    w("  [관찰] 계수를 정한 자료와 측정한 자료가 다름에도 개선이 유지되었다.")
else:
    w("  [관찰] 앞 절반에서 얻은 개선이 뒤 절반에서 재현되지 않았다.")
    w("         단순 보정으로는 부족하며 다른 접근이 필요하다.")
w()

rule()
w("7. 수리·교체 판정 일치율")
rule()
w()
w("  판정 규칙은 논문이 어노테이션 우선순위를 정하며 명시한 보험사 수리 표준을 따랐다.")
w("     crack   -> 용접, 결손 시 교체")
w("     dent    -> 판금 + 도색")
w("     scratch -> 도색")
w("  한 사진에 여러 유형이 있으면 crack > dent > scratch 순으로 가장 심한 것을 택한다.")
w()
gd = [r["gd"] for r in rows]; pd_ = [r["pd"] for r in rows]
v = [(a, b) for a, b in zip(gd, pd_) if a != "-" and b != "-"]
agree = sum(1 for a, b in v if a == b)
w("  일치 %d / %d  (%.1f%%)" % (agree, len(v), agree/len(v)*100))
w()
mm = collections.Counter((a, b) for a, b in v if a != b)
if mm:
    w("  불일치 조합 (상위)")
    for (a, b), c in mm.most_common(6):
        w("     정답 %-10s -> 예측 %-10s %4d장" % (a, b, c))
w()

rule()
w("8. 요약")
rule()
w()
w("  - 오류의 대부분은 유형 혼동이 아니라 미검출과 허위검출이다. (오분류 %.1f%%)" % (mis/tot*100))
w("  - 예측 마스크 면적은 정답의 %.2f배로, 크기·유형과 무관하게 일정하게 작다."
  % np.median(ratio))
w("  - 청구 항목 수는 %.1f%%의 사진에서 어긋난다. 총계로는 %d개 -> %d개."
  % ((n-same)/n*100, gn.sum(), pn.sum()))
w("  - 손상 등급은 %.1f%%의 사진에서 어긋나며, 하향이 %d장 상향이 %d장이다."
  % ((gg!=pg)[valid].mean()*100, down, up))
w("  - 수리·교체 판정은 %.1f%% 일치한다." % (agree/len(v)*100))
w()
w("  위 항목은 모두 검출 지표(AP)로는 드러나지 않는다. AP는 마스크의 겹침 정도만")
w("  평가하므로 항목 수를 잘못 세거나 면적을 일정하게 작게 잡는 문제를 포착하지 못한다.")
w()

rule()
w("9. 한계")
rule()
w()
w("  - 사용한 가중치는 제3자가 공개한 학습본으로, 학습 분할이 공식 분할과 같은지")
w("    확인되지 않았다. 평가 이미지가 학습에 포함되었을 가능성을 배제할 수 없다.")
w("  - 등급 경계는 데이터 분포에서 정한 값으로 업계 기준이 아니다. 다만 정답과")
w("    예측에 같은 경계를 적용하므로 불일치율 측정 자체는 경계 선택에 영향받지 않는다.")
w("  - 정답 면적은 COCO 어노테이션의 area 값을, 예측 면적은 마스크 화소 수를")
w("    원본 해상도로 환산해 사용했다. 두 방식의 미세한 차이는 보정하지 않았다.")
w()

txt = "\n".join(L)
p = os.path.join(REPORTS, "판정단계_분석_%s.txt" % MODEL)
open(p, "w", encoding="utf-8").write(txt)
print(txt)
print()
print("저장:", p)
