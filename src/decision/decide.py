# -*- coding: utf-8 -*-
"""6단계 판정 모듈 — 사진 한 장의 예측을 운전자에게 보여줄 판정으로 바꾼다 (웹이 이 함수를 그대로 부른다).

등급 체계 (2026-10-29 확정안 — docs/analysis/등급체계_크기깊이_사전등록.txt)
  뼈대 = 손상 유형(모델) + 크기 cm(모델 + 축척). 깊이는 운전자 선택 질문.
  크기    dent = 최대 길이(직경), scratch = 길이. 실무 기준선: dent 6cm · scratch 30cm (독일 스마트 수리 인정 범위,
          보험연구원 2025-17). 측정 오차 ±50% 안이면 범위로 표시 — 카드 합성 시험(11/1 반영, 카드축척_합성시험_사전등록.txt):
          카드가 사진 폭 15% 이상일 때 최종 길이 오차 90% 폭 ±47~50% (10/29 의 ±35% 는 축척 오차를 빼고 잰 값).
          축척(mm_per_px)이 없으면 cm 를 내지 않는다 — 사진 대비 %로 등급을 내면 촬영 거리에 따라 바뀌기 때문.
          카드가 사진 폭의 15% 미만으로 찍혔으면(card_width_frac) 축척 오차 90% 가 34.5% 라 cm 를 내지 않고 다시 찍기 안내.
  깊이    paint_exposed = 운전자 답 ("페인트가 벗겨져 다른 색이 보이나요?" True / False / None=모름).
          사진으로는 판정 불가 (덴트 깊이 라벨 일치도 카파 0.20). 찢어짐 · 깨짐은 crack 클래스가 따로 잡는다.
  등급    경미 = 기준선 이하 + 도장 멀쩡 / 중간 = 기준선 초과 또는 도장 벗겨짐 / 심각 = 교체 대상(crack · glass · lamp · tire)
          모르는 축이 있으면 가능한 등급의 범위로 표시 ('경미~중간').
  수리    4가지 방식(판금+도색 / 도색 / 교체·용접 / 교체)은 유형으로 정함. repair_note 로 더 싼 방법 가능성을 덧붙임.
          대표 판정은 작업 규모 순 (교체 > 교체·용접 > 판금+도색 > 도색).
  검토    대표 판정 유형의 최고 신뢰도가 TH_REVIEW 미만 (E2 시절 0.6, S4 는 유형별 값) · 손상 못 찾음 · 손상별 0.6 미만은 '확인 필요' (val 에서 고르고 test 확인)
  안내    guide = 촬영 안내 (업로드 화면용, 늘 같음). 손상을 못 찾으면 '손상 없음' 대신 다시 찍기 안내(retake=True, asks 맨 앞)
          — 실사진에서 못 찾는 경우가 많아(실사진_AIHub샘플_사전등록.txt) 못 찾음을 '없음' 으로 말하면 가장 위험함.
입력  preds = [{"cls", "conf", "mask": RLE 또는 HxW bool}], width, height,
      px2mm = 카드 평면 화소→mm 호모그래피 (scale/card_scale.py card_homography 의 두 번째 값, 없으면 None).
              카드 합성 시험과 같은 계산(length_mm: 원근을 펴고 잰 최대 길이)이라 ±50% 폭이 이 경로에서 확인된 값.
      mm_per_px = 화소 1개 = 몇 mm (눈금자 · 동전으로 직접 잰 확인용, px2mm 이 있으면 무시). 원근을 못 펴서 카드가
              기울면 오차가 커짐 — 웹은 px2mm 을 쓴다.
      paint_exposed = 운전자 답 (없으면 None),
      card_width_frac = 카드 긴 변 / 사진 폭 (scale/card_scale.py card_width_frac, 모르면 None)
출력  dict (JSON 으로 바로 보낼 수 있음)
"""
import os, sys
import numpy as np
import cv2
from pycocotools import mask as mu

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scale"))
from card_scale import length_mm  # noqa: E402

TAU_OUT, TAU_AREA, TAU_REVIEW = 0.25, 0.35, 0.6   # E2+M1-b 시절 값. 예전 분석 스크립트가 가져다 씀 — decide() 는 아래 S4 값을 씀
# 최종 검출기 S4 (2026-11-07, docs/analysis/판정문턱값_S4_재조정_사전등록.txt). S4 는 신뢰도를 낮게 내서 0.25 · 0.6 을 그대로 못 씀.
#   표시 = AI Hub 에서 오경보를 R0-a(0.25) 와 같게 맞춘 값 (검사 절반에서 확인). 길이 = 표시와 같게 (검증 안 된 선택).
#   확실 = E2 의 CarDD val 0.6 과 같은 사진 단위 정밀도 (AI Hub val3k 에서 고르고 val3kB 에서 확인). 타이어는 AI Hub 에 없어 예전 값.
#   scratch 확실은 0.181 → 0.394 (11/8, 근접사진_오경보_사전등록.txt E1: 0.181 은 표시 문턱값과 같아 거르지 못했음)
# S4 단독 값 (11/7~11/8 오전): TH_OUT scratch 0.180 · dent 0.073 · 깨짐 0.05 / TH_REVIEW scratch 0.394 · dent 0.423 · 깨짐 0.656 (decide_백업_1108_S4.py)
# 11/8 오후 검출기를 S4+s4b 앙상블로 바꾸며 같은 세 규칙으로 다시 맞춤 (S4앙상블_사전등록.txt, results/experiments/retune_ens.json).
#   타이어는 AI Hub 에 없어 예전 값 그대로 (앙상블에서 다시 확인 안 함).
TH_OUT = {"scratch": 0.203, "dent": 0.073, "crack": 0.05, "glass shatter": 0.05, "lamp broken": 0.05, "tire flat": 0.25}
TH_AREA = dict(TH_OUT)
TH_REVIEW = {"scratch": 0.469, "dent": 0.492, "crack": 0.626, "glass shatter": 0.626, "lamp broken": 0.626, "tire flat": 0.6}
LEN_BAND = 1.50                                    # 길이 측정 오차 폭 (±50%, 카드 축척 오차 포함)
CARD_MIN_FRAC = 0.15                               # 카드가 이보다 작게 찍히면 축척을 믿지 않음
SIZE_LIMIT_CM = {"dent": 6.0, "scratch": 30.0}     # 실무 기준선 (이 이하면 스마트 수리 · 무도장 복원 범위)
GRADES = ["경미", "중간", "심각"]
WORK_ORDER = {"교체": 0, "교체·용접": 1, "판금+도색": 2, "도색": 3}   # 작업 규모 순
TYPE_KO = {"dent": "찌그러짐", "scratch": "긁힘", "crack": "균열", "glass shatter": "유리 파손",
           "lamp broken": "램프 파손", "tire flat": "타이어 손상"}
REPAIR = {"dent": "판금+도색", "scratch": "도색", "crack": "교체·용접",
          "glass shatter": "교체", "lamp broken": "교체", "tire flat": "교체"}
REPAIR_NOTE = {"tire flat": "트레드 중앙의 작은 펑크는 수리 가능 — 현장 확인 필요",
               "crack": "결손이 없으면 용접, 떨어져 나간 부분이 있으면 교체"}
REPLACE_TYPES = ("crack", "glass shatter", "lamp broken", "tire flat")
# test 실측 (E2+M1-b, 신뢰도 0.25): 찾기율 · 표시한 것 중 맞은 비율  ※ S4 로 다시 재지 않음 (CarDD crack 경계는 S4 에서 더 약함)
RELIABILITY = {"glass shatter": "높음", "tire flat": "높음", "lamp broken": "높음",
               "dent": "보통", "scratch": "보통", "crack": "낮음"}
GRADED = ("dent", "scratch")
# 촬영 안내 (웹이 업로드 화면에 띄움). 근거: 실사진 검증(실사진_AIHub샘플_사전등록.txt)에서 멀리 찍어 손상이 작게 나온 탓이
# 찾기 차이의 약 15%p — 사진 대비 0.5% 미만 손상은 AI Hub 3~9% · CarDD 50~61% 만 찾음. 카드 조건은 카드 합성 시험.
SHOOT_GUIDE = ["차 전체가 아니라 손상 부위가 화면 가운데에 크게 보이도록 가까이서 찍어 주세요",
               "손상 바로 옆에 카드(신용카드 크기)를 대고, 카드가 화면 폭의 15% 이상 보이게 찍어 주세요",
               "빛이 강하게 반사되면 각도를 조금 바꿔서 찍어 주세요"]
RETAKE_MSG = ("손상을 찾지 못했어요. 손상이 없다는 뜻은 아니에요. 손상 부위가 화면 가운데에 크게 보이도록 "
              "더 가까이서 다시 찍어 주세요")


def _rle(m, h, w):
    if isinstance(m, dict):
        return m
    return mu.encode(np.asfortranarray(np.asarray(m, dtype=np.uint8)))


def image_extent(rles, width, height, **_):
    """사진 대비 면적 % (겹침은 한 번만). 참고 표시용 — 등급에는 쓰지 않는다."""
    return float(mu.area(mu.merge(rles))) / (width * height) * 100 if rles else 0.0


def length_px(rle):
    """최대 길이(볼록 껍질 위 가장 먼 두 점 사이, 화소)."""
    cs, _ = cv2.findContours(mu.decode(rle).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    h = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float64)
    return float(np.sqrt(((h[:, None] - h[None]) ** 2).sum(-1)).max())


def size_class(cls, cm):
    """기준선 대비 크기: '이하' / '초과' / '경계' (측정 오차 폭 안). cm 가 None 이면 None."""
    if cm is None:
        return None
    lim = SIZE_LIMIT_CM[cls]
    if lim / LEN_BAND <= cm <= lim * LEN_BAND:
        return "경계"
    return "이하" if cm < lim else "초과"


def grade_of(size, paint_exposed):
    """dent · scratch 등급. 모르는 축은 가능한 값을 모두 펼쳐 범위로. 반환 (표시 문자열, 확정 여부)."""
    sizes = {"이하": [0], "초과": [1], "경계": [0, 1], None: [0, 1]}[size]
    paints = {False: [0], True: [1], None: [0, 1]}[paint_exposed]
    gs = sorted({max(s, p) for s in sizes for p in paints})    # 어느 한 축이라도 '중간' 이면 중간
    if len(gs) == 1:
        return GRADES[gs[0]], True
    return "%s~%s" % (GRADES[gs[0]], GRADES[gs[-1]]), False


def graded_note(cls, size, paint_exposed):
    """더 싼 수리 가능성 안내 (4가지 수리 방식은 그대로 두고 덧붙임)."""
    if cls == "dent":
        if paint_exposed is False and size == "이하":
            return "도장이 멀쩡하고 6cm 이하 — 무도장 덴트 복원으로 더 싸게 될 수 있음"
        if paint_exposed is None and size in ("이하", "경계", None):
            return "도장이 멀쩡하면 무도장 덴트 복원 가능, 벗겨졌으면 판금+도색"
    if cls == "scratch":
        if paint_exposed is False:
            return "다른 색이 안 보이면 표면(코팅) 손상 — 광택 · 부분 보수로 될 수 있음 (현장 확인)"
        if paint_exposed is None:
            return "손톱이 걸리지 않으면 광택 · 부분 보수, 걸리거나 다른 색이 보이면 도색"
        if size == "초과":
            return "30cm 넘는 긁힘 — 판넬 단위 도색"
    return None


def length_cm(rle, px2mm=None, mm_per_px=None):
    """최대 길이 cm. px2mm 이 있으면 카드 평면으로 편 뒤 재고, 없으면 화소 길이 × mm_per_px."""
    if px2mm is not None:
        return length_mm(mu.decode(rle), np.asarray(px2mm, np.float64)) / 10
    if mm_per_px:
        return length_px(rle) * mm_per_px / 10
    return None


def decide(preds, width, height, mm_per_px=None, paint_exposed=None, card_width_frac=None, px2mm=None):
    scaled = px2mm is not None or bool(mm_per_px)
    card_small = bool(scaled and card_width_frac is not None and card_width_frac < CARD_MIN_FRAC)
    if card_small:
        px2mm, mm_per_px, scaled = None, None, False
    shown = [dict(p, rle=_rle(p["mask"], height, width)) for p in preds if p["conf"] >= TH_OUT.get(p["cls"], TAU_OUT)]
    reasons = []
    items = [{"type": p["cls"], "type_ko": TYPE_KO.get(p["cls"], p["cls"]), "conf": round(float(p["conf"]), 3),
              "area_pct": round(image_extent([p["rle"]], width, height), 2),
              "repair": REPAIR.get(p["cls"], "-"), "repair_note": REPAIR_NOTE.get(p["cls"]),
              "reliability": RELIABILITY.get(p["cls"], "-"), "certain": bool(p["conf"] >= TH_REVIEW.get(p["cls"], TAU_REVIEW))} for p in shown]
    by_type = {}
    for c in sorted({p["cls"] for p in shown}):
        ps = [p for p in shown if p["cls"] == c]
        mc = max(p["conf"] for p in ps)
        e = {"type_ko": TYPE_KO.get(c, c), "repair": REPAIR.get(c, "-"), "repair_note": REPAIR_NOTE.get(c),
             "max_conf": round(mc, 3), "certain": bool(mc >= TH_REVIEW.get(c, TAU_REVIEW))}
        if c in GRADED:
            big = [p for p in ps if p["conf"] >= TH_AREA.get(c, TAU_AREA)]
            cms = [length_cm(p["rle"], px2mm, mm_per_px) for p in big] if scaled else []
            cm = round(max(cms), 1) if cms and max(cms) > 0 else None
            sz = size_class(c, cm)
            g, ok = grade_of(sz, paint_exposed)
            e.update(length_cm=cm,
                     length_cm_range=[round(cm / LEN_BAND, 1), round(cm * LEN_BAND, 1)] if cm else None,
                     size_class=sz, size_limit_cm=SIZE_LIMIT_CM[c], grade=g, grade_confirmed=ok,
                     repair_note=graded_note(c, sz, paint_exposed) or e["repair_note"])
        elif c in REPLACE_TYPES:
            e.update(grade="심각", grade_confirmed=True)
        by_type[c] = e
    if not shown:
        decision = {"repair": None, "decided_by": None, "confirmed": False, "grade": None}
        reasons.append("손상을 찾지 못함 — 손상 없음으로 판정하지 않음 (찌그러짐 · 긁힘 · 균열은 놓칠 수 있음, 다시 찍기 안내)")
    else:
        order = sorted(by_type, key=lambda c: (WORK_ORDER.get(REPAIR.get(c, ""), 9), -by_type[c]["max_conf"]))
        sev = order[0]; ok = by_type[sev]["certain"]
        decision = {"repair": REPAIR.get(sev, "-"), "decided_by": sev, "decided_by_ko": TYPE_KO.get(sev, sev), "confirmed": ok,
                    "grade": by_type[sev].get("grade"),
                    "all_repairs": [{"type_ko": by_type[c]["type_ko"], "repair": by_type[c]["repair"], "certain": by_type[c]["certain"]}
                                    for c in order]}
        if not ok:
            reasons.append("대표 판정을 정한 %s 의 확신이 낮음 (%.2f)" % (TYPE_KO.get(sev, sev), by_type[sev]["max_conf"]))
        for c in order[1:]:
            if not by_type[c]["certain"]:
                reasons.append("%s 은(는) 확신이 낮아 확인 필요 (%.2f)" % (by_type[c]["type_ko"], by_type[c]["max_conf"]))
    asks = []    # 웹이 운전자에게 띄울 안내 · 질문 (판정을 좁히는 용도 — 검토 필요와는 별개)
    if not shown:
        asks.append(RETAKE_MSG)    # 못 찾았을 때 '손상 없음' 이라고 하지 않고 다시 찍기를 안내
    if any(c in GRADED for c in by_type):
        if card_small:
            asks.append("카드가 너무 작게 찍혀 크기를 잴 수 없어요. 더 가까이서 카드가 화면 폭의 15% 이상 보이게 다시 찍어 주세요")
        elif not scaled:
            asks.append("크기를 재려면 손상 바로 옆에 카드(신용카드 크기)를 대고, 카드가 화면 폭의 15% 이상 보이게 한 장 더 찍어 주세요")
        if paint_exposed is None:
            asks.append("페인트가 벗겨져 다른 색(흰색 · 회색 바탕, 금속, 녹)이 보이나요?")
    return {"items": items, "by_type": by_type, "decision": decision,
            "review_required": bool(reasons), "review_reasons": reasons, "asks": asks,
            "retake": not shown, "guide": SHOOT_GUIDE,
            "price": None,      # 가격 연결은 보류 (지원 차종 가격표 준비 후)
            "size_basis": ("카드 축척 (원근 보정)" if px2mm is not None else "직접 넣은 축척" if mm_per_px else
                           "카드가 작게 찍힘 — 크기 미측정" if card_small else "축척 없음 — 크기 미측정")}


def legacy_grade_of(x, G1=11.87, G2=28.78, band=1.2):
    """구 체계 (사진 대비 면적 3등분, 10/28) — check_decide.py 재현용. 새 판정에는 쓰지 않는다."""
    for i, G in enumerate((G1, G2)):
        if G / band <= x <= G * band:
            return "%s~%s" % (GRADES[i], GRADES[i + 1]), False
    g = 0 if x < G1 else (2 if x > G2 else 1)
    return GRADES[g], True
