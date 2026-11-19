# -*- coding: utf-8 -*-
"""손상 유형별 시스템 출력 규격을 실측값에서 생성한다."""
import json, os
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
d = json.load(open(os.path.join(RESULTS, "analyze374_yolov8s.json"), encoding="utf-8"))
d11 = json.load(open(os.path.join(RESULTS, "analyze374_yolo11x.json"), encoding="utf-8"))

def stats(dd):
    pairs = dd["pairs"]
    out = {}
    for c in ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]:
        r = [p[1] / max(p[0], 1e-9) for p in pairs if p[2] == c]
        p = dd["percls"].get(c, {})
        tp, mc, fn, fp = p.get("정탐",0), p.get("오분류",0), p.get("미검출",0), p.get("허위검출",0)
        ngt = tp + mc + fn
        out[c] = dict(n=ngt, recall=tp/ngt*100 if ngt else 0, fp=fp,
                      ratio=float(np.median(r)) if r else None, cnt=len(r))
    return out
A, C = stats(d), stats(d11)

SPEC = {
 "glass shatter": dict(ko="유리 파손", 수리="교체", 근거="저희 정의 (논문 미명시)",
    kapa="가능 — 전 창유리 458건 등록", 단서="후면 유리는 등록 0건",
    질문="촬영 방향 (앞/뒤)", 부품후보="전 창유리 / 후 창유리"),
 "tire flat": dict(ko="타이어 손상", 수리="확인 필요", 근거="저희 정의 (논문 미명시)",
    kapa="불가 — 타이어·휠 등록 0건", 단서="펑크 수리인지 교체인지 사진으로 구분 불가",
    질문="없음", 부품후보="—"),
 "lamp broken": dict(ko="램프 파손", 수리="교체", 근거="저희 정의 (논문 미명시)",
    kapa="부분 가능 — 안개등 73 · 방향지시등 61 · 제동등 47 · 주간주행등 10",
    단서="전조등 등록 0건", 질문="촬영 방향 (앞/뒤)",
    부품후보="앞: 안개등·주간주행등·차폭등·전 방향지시등 / 뒤: 제동등·후퇴등·후 방향지시등·미등"),
 "scratch": dict(ko="긁힘", 수리="도색", 근거="논문 III-B 명시",
    kapa="해당 없음 — 공임 항목", 단서="", 질문="없음", 부품후보="—"),
 "dent": dict(ko="찌그러짐", 수리="판금 + 도색", 근거="논문 III-B 명시",
    kapa="해당 없음 — 공임 항목", 단서="", 질문="없음", 부품후보="—"),
 "crack": dict(ko="균열", 수리="용접 · 결손 시 교체", 근거="논문 III-B 명시",
    kapa="불가 — 어느 부품인지 특정 못 함", 단서="KAPA에 범퍼커버 등은 있으나 매칭 불가",
    질문="없음", 부품후보="—"),
}
ORDER = ["glass shatter", "tire flat", "lamp broken", "scratch", "dent", "crack"]

L = []
def w(s=""): L.append(s)
def rule(c="=", n=78): w(c * n)

rule(); w("손상 유형별 시스템 출력 규격"); rule()
w()
w("374장 실측값을 근거로 유형마다 무엇을 출력하고 무엇을 출력하지 않을지 정한다.")
w("수치는 YOLOv8s 기준이며 괄호 안은 YOLO11x 교차 확인값이다.")
w()

for c in ORDER:
    s = SPEC[c]; a, cc = A[c], C[c]
    rule("-")
    w("[%s]  %s" % (c, s["ko"]))
    rule("-")
    w()
    w("  측정값 (정답 %d건)" % a["n"])
    w("     찾아낸 비율     %5.1f%%   (교차 %5.1f%%)" % (a["recall"], cc["recall"]))
    w("     허위검출        %5d건   (교차 %5d건)" % (a["fp"], cc["fp"]))
    w("     면적비          %5.3f배  (교차 %5.3f배)" % (a["ratio"], cc["ratio"]))
    w("     면적 보정계수   x%.2f" % (1 / a["ratio"]))
    w()
    w("  출력")
    w("     손상 유형       %s" % s["ko"])
    w("     수리 방식       %s" % s["수리"])
    w("     근거            %s" % s["근거"])
    w("     보정 면적       원 면적 x %.2f" % (1 / a["ratio"]))
    w("     부품 가격       %s" % s["kapa"])
    if s["단서"]:
        w("     단서            %s" % s["단서"])
    if s["질문"] != "없음":
        w("     사용자 확인     %s" % s["질문"])
        w("     부품 후보       %s" % s["부품후보"])
    w()
    lvl = ("높음" if a["recall"] >= 85 else "보통" if a["recall"] >= 70 else "낮음")
    w("  신뢰 표시         탐지 신뢰도 [%s]" % lvl)
    if a["recall"] < 70:
        w("     -> 정답의 %.0f%%를 놓치므로 이 유형이 없다고 표시해서는 안 된다."
          % (100 - a["recall"]))
        w("        화면에 '이 유형은 누락 가능성이 높음'을 함께 띄운다.")
    if a["fp"] > a["n"] * 0.5:
        w("     -> 허위검출이 정답 수의 %.0f%%에 달한다. 표시하되 검토 대상으로 둔다."
          % (a["fp"] / a["n"] * 100))
    w()

rule()
w("요약표")
rule()
w()
w("  %-14s %8s %8s %7s %-10s %s" % ("유형", "찾은비율", "면적보정", "질문", "수리방식", "부품가격"))
w("  " + "-" * 76)
for c in ORDER:
    s, a = SPEC[c], A[c]
    kp = "가능" if s["kapa"].startswith("가능") else ("부분" if s["kapa"].startswith("부분") else "없음")
    q = "필요" if s["질문"] != "없음" else "-"
    w("  %-14s %7.1f%% %8.2f %7s %-10s %s"
      % (SPEC[c]["ko"], a["recall"], 1/a["ratio"], q, s["수리"], kp))
w()

rule()
w("응답 형식 예시")
rule()
w()
ex = {
 "image_id": "a1b2c3",
 "damages": [
   {"type": "glass shatter", "type_ko": "유리 파손", "confidence": 0.94,
    "area_px": 128400, "area_corrected_px": 193400, "area_ratio_pct": 28.7,
    "repair": "교체", "repair_source": "자체 정의",
    "part_lookup": {"available": True, "category": "외장부품 / 창 유리",
                    "needs_user_input": ["촬영 방향"],
                    "candidates": ["전 창유리", "후 창유리"], "note": "후면 유리는 등록 가격 없음"},
    "reliability": "높음"},
   {"type": "dent", "type_ko": "찌그러짐", "confidence": 0.71,
    "area_px": 41200, "area_corrected_px": 56400, "area_ratio_pct": 8.4,
    "repair": "판금 + 도색", "repair_source": "논문 III-B",
    "part_lookup": {"available": False, "reason": "공임 항목 — 부품 가격 체계에 없음"},
    "reliability": "낮음", "warning": "이 유형은 정답의 39%를 놓침"}
 ],
 "summary": {"items": 2, "total_area_ratio_pct": 37.1, "grade": "심각",
             "primary_repair": "교체",
             "review_required": True,
             "review_reason": ["항목 수 오차 49%", "낮은 신뢰도 항목 포함"]}
}
for line in json.dumps(ex, ensure_ascii=False, indent=2).split("\n"):
    w("  " + line)
w()

rule()
w("설계 원칙")
rule()
w()
w("  1. 모르는 것은 빈칸으로 두지 않고 이유를 적는다.")
w("     '부품 가격 없음'이 아니라 '공임 항목이라 부품 가격 체계에 없음'.")
w()
w("  2. 유형마다 신뢰 수준을 다르게 표시한다.")
w("     유리 97%와 균열 57%를 같은 모양으로 보여주면 오해를 부른다.")
w()
w("  3. 면적은 유형별 보정계수를 적용한 값을 함께 보여준다.")
w("     보정 전후를 모두 표시해 무엇을 했는지 드러낸다.")
w()
w("  4. 사용자에게 묻는 것은 최소로, 그러나 물어야 할 때는 묻는다.")
w("     촬영 방향 한 번으로 등화 후보가 21개에서 4~5개로 줄어든다.")
w()
w("  5. 검토 필요 여부를 시스템이 스스로 판단해 표시한다.")
w("     항목 수 오차가 40~49%이므로 자동 확정은 불가하다.")
w()

txt = "\n".join(L)
p = os.path.join(REPORTS, "유형별_출력규격.txt")
open(p, "w", encoding="utf-8").write(txt)
print(txt)
print(); print("저장:", p)
