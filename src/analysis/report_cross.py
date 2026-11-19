# -*- coding: utf-8 -*-
"""두 모델 교차 검증 절을 만들어 기존 보고서 뒤에 붙인다."""
import json, os, collections
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
G1, G2 = 11.87, 28.78
CANON = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]

def load(tag):
    d = json.load(open(os.path.join(RESULTS, "analyze374_%s.json" % tag), encoding="utf-8"))
    t = d["tally"]; tot = sum(t.values())
    rows, pairs = d["rows"], d["pairs"]
    ga = np.array([p[0] for p in pairs]); pa = np.array([p[1] for p in pairs])
    ratio = pa / np.maximum(ga, 1e-9)
    gn = np.array([r["gn"] for r in rows]); pn = np.array([r["pn"] for r in rows])
    gg = np.array([r["gg"] for r in rows]); pg = np.array([r["pg"] for r in rows])
    v = (gg >= 0) & (pg >= 0)
    gd = [r["gd"] for r in rows]; pd_ = [r["pd"] for r in rows]
    vv = [(a, b) for a, b in zip(gd, pd_) if a != "-" and b != "-"]
    return dict(
        d=d, tot=tot,
        정탐=t.get("정탐",0)/tot*100, 오분류=t.get("오분류",0)/tot*100,
        미검출=t.get("미검출",0)/tot*100, 허위=t.get("허위검출",0)/tot*100,
        면적비=float(np.median(ratio)), 과소=float((ratio<1).mean()*100),
        상관=float(np.corrcoef(np.log10(np.maximum(ga,1)), ratio)[0,1]),
        항목불일치=float((gn!=pn).mean()*100), 항목합=int(pn.sum()), 정답합=int(gn.sum()),
        적게=float((pn<gn).mean()*100), 많게=float((pn>gn).mean()*100),
        등급불일치=float((gg!=pg)[v].mean()*100),
        하향=int(((pg<gg)&v).sum()), 상향=int(((pg>gg)&v).sum()),
        수리일치=sum(1 for a,b in vv if a==b)/len(vv)*100)

A, Bm = load("yolov8s"), load("yolo11x")
L = []
def w(s=""): L.append(s)

w(); w("=" * 78)
w("10. 두 모델 교차 검증")
w("=" * 78)
w()
w("  같은 374장을 성격이 다른 두 모델로 각각 분석했다.")
w("  한쪽에만 나타나는 현상은 모델의 특성이고, 양쪽에 같이 나타나는 현상은")
w("  과제 자체의 성질로 볼 수 있다.")
w()
w("     %-22s %12s %12s" % ("", "YOLOv8s", "YOLO11x"))
w("     %-22s %12s %12s" % ("모델 크기", "23MB", "119MB"))
w("     %-22s %12s %12s" % ("학습", "50 epoch", "300 epoch"))
w("     %-22s %12s %12s" % ("입력 해상도", "1024px", "1280px"))
w()
w("  [양쪽이 일치하는 항목] — 모델을 바꿔도 남는 문제")
w()
w("     %-24s %11s %11s %10s" % ("항목", "YOLOv8s", "YOLO11x", "차이"))
w("     " + "-" * 60)
same = [("오분류 비율(%)", A["오분류"], Bm["오분류"]),
        ("면적비 중앙값(배)", A["면적비"], Bm["면적비"]),
        ("면적 과소추정(%)", A["과소"], Bm["과소"]),
        ("크기-면적비 상관", A["상관"], Bm["상관"]),
        ("등급 불일치(%)", A["등급불일치"], Bm["등급불일치"]),
        ("수리 판정 일치(%)", A["수리일치"], Bm["수리일치"])]
for n, a, b in same:
    w("     %-24s %11.2f %11.2f %+10.2f" % (n, a, b, b - a))
w()
w("     면적비가 두 모델 모두 %.2f배로 같다. 학습량이 6배, 모델 크기가 5배 차이나는데도"
  % A["면적비"])
w("     동일한 값이 나왔다. 특정 모델의 결함이 아니라, 사람이 수리 대상 범위를")
w("     표시하는 방식과 모델이 학습하는 목표 사이의 구조적 차이로 보인다.")
w()
w("     오분류가 양쪽 모두 2% 미만인 것도 같다. 유형 혼동은 이 과제의 주된 문제가")
w("     아니라는 점이 두 모델에서 재확인되었다.")
w()
w("  [양쪽이 갈리는 항목] — 모델 선택에 따라 달라지는 문제")
w()
w("     %-24s %11s %11s" % ("항목", "YOLOv8s", "YOLO11x"))
w("     " + "-" * 48)
diff = [("미검출 비율(%)", A["미검출"], Bm["미검출"]),
        ("허위검출 비율(%)", A["허위"], Bm["허위"]),
        ("항목 수 적게 셈(%)", A["적게"], Bm["적게"]),
        ("항목 수 많게 셈(%)", A["많게"], Bm["많게"])]
for n, a, b in diff:
    w("     %-24s %11.1f %11.1f" % (n, a, b))
w()
w("     항목 수 총계   정답 %d개" % A["정답합"])
w("        YOLOv8s  %4d개  (%+.1f%%)  — 하나를 여럿으로 쪼개는 경향"
  % (A["항목합"], (A["항목합"]-A["정답합"])/A["정답합"]*100))
w("        YOLO11x  %4d개  (%+.1f%%)  — 여럿을 하나로 합치는 경향"
  % (Bm["항목합"], (Bm["항목합"]-Bm["정답합"])/Bm["정답합"]*100))
w()
w("     등급 오차 방향")
w("        YOLOv8s  하향 %3d장 / 상향 %2d장" % (A["하향"], A["상향"]))
w("        YOLO11x  하향 %3d장 / 상향 %2d장" % (Bm["하향"], Bm["상향"]))
w()
w("     두 모델이 반대 방향으로 틀린다. 작은 모델은 청구 항목을 부풀리고")
w("     큰 모델은 줄인다. 견적 시스템 입장에서는 성격이 전혀 다른 오류다.")
w()
w("  [정리]")
w()
w("     면적을 일정하게 작게 잡는 문제는 모델을 바꿔도 사라지지 않는다.")
w("     따라서 모델 교체가 아니라 보정이나 후처리로 다뤄야 한다.")
w()
w("     반면 항목 수 오차는 모델에 따라 방향이 바뀌므로, 어떤 모델을 쓰든")
w("     그대로 견적에 반영해서는 안 되며 시스템이 검토 단계를 두어야 한다.")
w()

txt = "\n".join(L)
base = open(os.path.join(REPORTS, "판정단계_분석_yolov8s.txt"), encoding="utf-8").read()
# 한계 절 앞에 교차검증을 넣는다
key = "=" * 78 + "\n9. 한계"
if key in base:
    merged = base.replace(key, txt.strip("\n") + "\n\n" + key, 1)
else:
    merged = base + txt
out = os.path.join(REPORTS, "판정단계_분석.txt")
open(out, "w", encoding="utf-8").write(merged)
print(txt)
print("저장:", out)
