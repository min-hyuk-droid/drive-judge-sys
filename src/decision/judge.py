# -*- coding: utf-8 -*-
"""운행 판정 모듈 — 사진 한 장 (+ 운전자 답) → 운행 가능 / 점검 권장 / 수리 필요 / 판정 불가

기준 문서  docs/analysis/판정규칙_정의서_초안.txt (11/19 결정 반영). 숫자는 정답 200장을 보기 전에 정함.
변경      v8 (11/27): 6cm · 22cm 는 근거 없이 정한 값이라 모두 삭제. 크기 질문 없음, 찌그러짐 '접힘 · 패임 없음' 답이면 운행 가능,
          '22cm 넘음 → 수리 필요' (찌그러짐 · 깨짐) 없앰. v7 = judge_백업_1127_v7.py
변경      v7 (11/27, 결정 · 근거 docs/analysis/법령근거_정리.txt 5절): 찌그러짐 6cm 기준 → '접힘 · 깊은 패임' 질문 (금감원 2019 경미손상 유형 ③),
          깨짐에 '구멍 · 찢어짐' 질문 추가 (예 → 수리 필요, 금감원 2016), 긁힘에 '철판 드러나면 빨리 도색' 안내 (기아 사용자 매뉴얼). v6 = judge_백업_1127_v6.py
변경      v4 (11/19, 법령 대조): 휠 찌그러짐 → 수리 필요 (자동차규칙 제12조②). 법령 근거 질문 추가 — 날카로움(제19조⑥) · 번호판(자동차관리법 제10조) ·
          타이어 옆면(제12조②) · 본넷 걸쇠(제21조). '소리' 질문은 운행 가능일 때만. v3 = judge_백업_1119_v3.py
변경      v3 (11/19, 정답 200장 평가 후): 부위 모르는 긁힘 · 찌그러짐도 크기로 판정 + 램프 질문, 확신 낮은 가벼운 손상만이면 운행 가능 + 안내.
          → 200장은 이 변경을 고르는 데 쓰였으므로 v3 성능은 새 100장(data/judge_gt2)으로 잼. v2 = judge_백업_1119_v2.py
원칙      같은 부위라도 '크기' 로 판정이 갈림 (11/19 결정). 단 유리 · 사이드미러 · 타이어 · 램프는 조금이라도 손상되면 수리 필요.
          안전 쪽: '운행 가능' 은 모든 손상이 경미하고 · 부위를 알고 · 확신 문턱값(decide.TH_REVIEW)을 넘는 손상이 있을 때만.
          '수리 필요' 는 확신 문턱값을 넘는 손상으로만. 확신 낮은 심한 손상은 '점검 권장 + 확인 필요' (운행 가능으로는 안 내림).
          여러 손상이면 가장 심한 판정. 손상을 못 찾으면 판정 불가(다시 찍기).
크기      11/27 v7: 찌그러짐은 '접힘 · 깊은 패임' 답 + '22cm 넘음' 여부로 판정 (6cm 기준은 안 씀). 매우 큼 > 22cm (축구공 지름 약 22cm)
          (v6 까지: 작음 ≤ 6cm / 중간 / 매우 큼 3단계)
          카드 축척이 있으면 최대 길이 cm (decide.length_cm, ±50%). 없으면 운전자 답 size = small / medium / large.
          램프는 크기와 상관없이 손상이 있으면 수리 필요 (11/19, 법 기준).
부위      부위 모델 + 램프 보완 규칙 + 묶음 대체 (부위모델_사전등록.txt).
입력      judge(dp, parts, width, height, px2mm=None, mm_per_px=None, card_width_frac=None, answers=None)
          dp = [{"cls", "conf", "mask"(RLE)}], parts = [(부위, 신뢰도, HxW bool)]
          answers: loose · light · lamp_damage · sharp · hole · plate · tire · hood · door · fold · noise = True/False/None (paint 는 11/19 뺌), size = "small"/"medium"/"large"/None
출력      dict (웹에 그대로 보냄)
"""
import os, sys
import numpy as np
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from decide import TH_REVIEW, TYPE_KO, length_cm, CARD_MIN_FRAC  # noqa: E402

LEVELS = ["운행 가능", "점검 권장", "수리 필요"]
UNDECIDED = "판정 불가"
PART_KO = {"front_bumper": "앞범퍼", "rear_bumper": "뒷범퍼", "front_fender": "앞휀더", "rear_fender": "뒷휀더",
           "front_door": "앞문", "rear_door": "뒷문", "bonnet": "본넷", "trunk_lid": "트렁크", "rocker_panel": "사이드 하단(락커패널)",
           "head_lamp": "헤드램프", "rear_lamp": "리어램프", "side_mirror": "사이드미러", "front_wheel": "앞바퀴", "rear_wheel": "뒷바퀴"}
GROUP = {"front_bumper": "범퍼", "rear_bumper": "범퍼", "front_fender": "패널", "rear_fender": "패널", "front_door": "패널",
         "rear_door": "패널", "bonnet": "패널", "trunk_lid": "패널", "rocker_panel": "패널",
         "head_lamp": "램프", "rear_lamp": "램프", "side_mirror": "미러", "front_wheel": "휠", "rear_wheel": "휠"}
PART_CONF, LAMP_CONF, LAMP_FRAC = 0.25, 0.10, 0.10
SMALL_CM, HUGE_CM = 6.0, 22.0       # 작음 ≤ 6cm (decide.SIZE_LIMIT_CM dent) · 매우 큼 > 22cm (축구공)
SCRATCH_LONG_CM = 30.0              # 긴 긁힘 (decide.SIZE_LIMIT_CM scratch, 실무 기준선)
LAMP_BIG_FRAC = 0.25                # (11/19 이후 판정에 안 씀 — 램프는 크기 무관 수리 필요. 출력 lamp_frac 참고용)
MANY = 3                            # 확신 넘는 찌그러짐 · 긁힘이 3개 이상이면 '여러 개' → 점검 권장 (정하고 씀). 11/23 v6: 찌그러짐이 1개 이상일 때만
MULTI_FRAC = 0.20                   # 한 찌그러짐이 패널 2개 이상을 각각 20% 넘게 덮으면 최소 점검 권장
SIZES = ["small", "medium", "large"]   # 11/27 v7: 찌그러짐 판정에는 'large(22cm 넘음)' 인지만 씀. small · medium 은 둘 다 '22cm 이하' (웹 보기도 2개)
SIZE_KO = {"small": "작음", "medium": "중간", "large": "매우 큼"}
# 사진상 크기 (문구 전용): 찌그러짐 면적이 사진의 3% 미만 작은 · 12% 이상 큰. 정답 300장의 사용자 크기 체크와 54% 일치 (11/19) → 판정에는 안 씀
PHOTO_SMALL, PHOTO_LARGE = 0.03, 0.12
SIZE_PHOTO_KO = {"small": "작은", "medium": "중간", "large": "큰"}

# 근거 조문 — docs/analysis/법령근거_정리.txt (2026-11-19 국가법령정보센터 원문 확인). 자동차규칙 = 자동차 및 자동차부품의 성능과 기준에 관한 규칙
LAW = {"lamp": "자동차관리법 시행규칙 [별표 15] 18) 라): 등화장치는 정위치에 견고히 부착되어 작동에 이상이 없고, 손상이 없어야 함",
       "mirror": "자동차규칙 제50조 · [별표 15] 후사경: 좌·우 및 뒤쪽 상황을 확인할 수 있어야 함",
       "tire": "자동차규칙 제12조 ②: 타이어 및 주행장치는 갈라지거나 금이 가는 등의 손상이 없어야 함",
       "wheel": "자동차규칙 제12조 ②: 타이어 및 주행장치 각부는 갈라지거나 금이 가는 등의 손상이 없어야 함",
       "sharp": "자동차규칙 제19조 ⑥: 차체 외형은 예리하게 각이 지거나 돌출되어 위험을 줄 우려가 없어야 함",
       "loose": "자동차규칙 제19조 ① 1호: 차체는 진동·충격 등으로 이완되지 않도록 견고하게 붙어 있어야 함",
       "deform": "자동차관리법 시행규칙 [별표 15] 12) 가): 차체 및 차대의 변형이 없어야 함",
       "glass": "자동차규칙 제94조 ①: 운전자의 전방·후방 시계범위를 확보하는 구조여야 함 (유리 금·파손을 직접 정한 조문은 없음)"}
# 운행 금지의 근거 — '수리 필요' 일 때 화면에 함께 보여 줌
BASIS = ["자동차관리법 제29조 ①: 자동차안전기준에 적합하지 아니하면 운행하지 못함 (위반 시 제84조 ④ 100만원 이하 과태료)",
         "도로교통법 제40조: 정비불량차를 운전하거나 운전하게 해서는 안 됨 (위반 시 제153조 ① 6개월 이하 징역 또는 200만원 이하 벌금 · 구류)"]
# 11/19 v4 — 법령 대조로 추가한 근거 (docs/analysis/법령근거_정리.txt 4절)
LAW.update({
    "plate": "자동차관리법 제10조 ③④⑤: 등록번호판이 떨어지거나 알아보기 어렵게 된 경우 다시 부착해야 하며, 그런 자동차는 운행하지 못함",
    "hood": "자동차규칙 제21조: 자동차의 후드에는 견고한 후드걸쇠장치를 설치해야 함",
    "door": "자동차규칙 제29조 ④: 승강구 잠금장치는 잠긴 상태에서 바깥쪽 문걸쇠로 열리지 않아야 함"})
# 11/27 v7 — 법령 조문이 아닌 근거 (2026-11-27 원문 확인, docs/analysis/법령근거_정리.txt 5절). 화면 '기준' 줄에 보이되,
#            이것만으로 수리 필요가 되면 운행 금지 법 조문(BASIS)은 보여 주지 않음 (법 위반이라고 말할 근거가 없으므로)
REF = {"hole": "금융감독원 경미손상 수리기준 (2016): 범퍼에 구멍이 나거나 찢어진 경우는 기능상 · 안전상 문제가 있는 손상으로 봄 (법령 조문 아님)"}
# 11/27: 결과 카드 안내 문구에는 출처를 쓰지 않고, 출처는 note_refs 로 따로 내서 '분석 자세히' 에만 보여 줌
NOTE_FOLD_OK = "접힘이나 깊은 패임이 없는 가벼운 찍힘은 차량안전에 지장이 없는 손상으로 봐요."
NOTE_SCRATCH = "긁힌 곳에 철판(금속)이 드러나 보이면 녹이 빨리 번질 수 있어요. 운행은 괜찮지만 빨리 도색하는 게 좋아요."
NOTE_REF = {NOTE_FOLD_OK: "가벼운 찍힘 안내: 금융감독원 보도자료 (2019.1.21) 경미손상 유형 ③ '긁힘, 찍힘 등으로 소재의 일부 손상(꺽임, 패임 없음)', 차량안전에 지장이 없는 외장부품 손상",
            NOTE_SCRATCH: "도색 안내: 기아 사용자 매뉴얼 '외장 손질', 노출된 금속 표면은 빨리 녹슬어 차의 표면이 크게 손상될 수 있음"}
ANSWER_LAW = {"loose": LAW["loose"], "light": LAW["lamp"], "lamp_damage": LAW["lamp"], "sharp": LAW["sharp"],
              "plate": LAW["plate"], "tire": LAW["tire"], "hood": LAW["hood"], "door": LAW["door"], "hole": REF["hole"]}
ASKS = {"loose": ("범퍼나 부품이 덜렁거리거나 차체와 틈이 벌어졌나요?", "예 → 수리 필요"),
        "light": ("라이트 · 방향지시등 · 브레이크등이 켜지지 않나요?", "예 → 수리 필요"),
        "lamp_damage": ("라이트 덮개에 금 · 깨짐 · 긁힘이 있나요? (작아도 해당)", "예 → 수리 필요 (법 기준: 등화장치는 손상이 없어야 함)"),
        "sharp": ("깨진 부분이 날카롭거나 바깥으로 튀어나와 있나요?", "예 → 수리 필요 (법 기준: 차체에 예리하게 돌출된 부분이 없어야 함)"),
        "plate": ("번호판이 떨어졌거나 글자를 알아보기 어렵게 손상됐나요?", "예 → 수리 필요 (법 기준: 알아보기 곤란한 번호판으로 운행 금지)"),
        "tire": ("타이어 옆면이 찢어지거나 부풀어 오른 곳이 있나요?", "예 → 수리 필요 (법 기준: 타이어에 갈라지거나 금이 간 손상이 없어야 함)"),
        "hood": ("본넷(보닛)이 제대로 닫히지 않거나 들떠 있나요?", "예 → 수리 필요 (법 기준: 견고한 후드걸쇠장치)"),
        "door": ("문이 잘 안 열리거나 안 닫히나요?", "예 → 수리 필요"),
        # 11/27 v7: 금감원 2016 '구멍이 나거나 찢어진 경우 기능상 · 안전상 문제' / 2019 유형 ③ '꺽임, 패임 없음' 이 경미손상
        "hole": ("깨진 곳에 구멍이 뚫리거나 찢어진 데가 있나요?", "예 → 수리 필요 (구멍 · 찢어짐은 충격 흡수 기능에 문제가 있는 손상)"),
        "fold": ("찌그러진 곳이 접혀 꺾였거나 깊게 패였나요?", "예 → 점검 권장 / 아니오 → 운행 가능"),
        "size": ("가장 큰 찌그러짐이나 깨짐이 축구공(지름 약 22cm)보다 큰가요?", "22cm 넘으면 수리 필요"),
        "noise": ("주행 중 덜컹거리거나 바람 소리가 나나요?", "예 → 점검 권장 이상"),
}
# 11/20: 운전자 답으로 판정이 올라갔을 때 카드에 보여 줄 짧은 문구
ANS_SHORT = {"loose": "부품이 덜렁거리거나 차체와 틈이 벌어짐", "light": "라이트 · 방향지시등 · 브레이크등이 켜지지 않음",
             "lamp_damage": "라이트 덮개에 금 · 깨짐 · 긁힘이 있음", "sharp": "깨진 부분이 날카롭거나 튀어나옴",
             "plate": "번호판이 떨어졌거나 알아보기 어려움", "tire": "타이어 옆면이 찢어지거나 부풀어 오름",
             "hood": "본넷이 제대로 닫히지 않거나 들떠 있음", "door": "문이 잘 안 열리거나 안 닫힘",
             "hole": "깨진 곳에 구멍이 뚫리거나 찢어짐", "noise": "주행 중 덜컹거리거나 바람 소리가 남"}
WARN_BY_ANSWER = "사진에서는 확실한 손상을 찾지 못했지만, 답해 주신 내용 기준으로 판정했어요."
# 11/20: 위치를 맞게 찾았는데 확신만 낮은 사고 사진(310장 중 71장)에서도 틀린 말이 안 되게 바꿈 (사용자 선택 4번)
WARN_UNSURE = ("표시된 곳이 실제 손상이 맞는지 확인해 주세요. "
               "손상이 아닌 곳을 표시했다면, 손상 부위가 크게 나오도록 다시 찍어 주세요.")
LIMIT = ("외관 사진으로만 본 판정입니다. 프레임 · 하체 · 엔진 · 센서 내부는 보지 못하니, 사고 직후라면 정비소 점검을 권합니다. "
         "법령 기준은 참고용으로 적용한 것이며, 실제 자동차검사 · 단속 판정과 다를 수 있습니다.")


def _dec(m, h, w):
    return mu.decode(m).astype(bool) if isinstance(m, dict) else np.asarray(m, bool)


def part_of(dm, parts):
    """손상 마스크 → (부위, 겹친 패널 목록, 램프 면적 대비 손상 비율). 램프 보완 규칙 먼저."""
    area = max(int(dm.sum()), 1)
    ov = [(n, cf, float((pm & dm).sum()) / area, pm) for n, cf, pm in parts]
    lam = [(n, c, pm) for n, cf, c, pm in ov if GROUP[n] == "램프" and cf >= LAMP_CONF and c > LAMP_FRAC]
    lamp_frac = None
    if lam:
        part, _, pm = max(lam, key=lambda t: t[1])
        lamp_frac = float((pm & dm).sum()) / max(int(pm.sum()), 1)
    else:
        ok = [(n, c) for n, cf, c, _ in ov if cf >= PART_CONF and c > 0]
        part = max(ok, key=lambda t: t[1])[0] if ok else None
        if part is None:    # 묶음 대체: 0.10 이상 후보가 모두 같은 묶음이면 그 묶음 (검증 3% 못 정함 1.06 → 0.72%, 묶음 +0.25)
            lo = [(n, c) for n, cf, c, _ in ov if cf >= LAMP_CONF and c > 0]
            if lo and len({GROUP[n] for n, _ in lo}) == 1:
                part = max(lo, key=lambda t: t[1])[0]
    panels = sorted({n for n, cf, c, _ in ov if cf >= PART_CONF and c > MULTI_FRAC and GROUP[n] in ("패널", "범퍼")})
    return part, panels, lamp_frac


def size_of(cm, answer):
    if cm:
        return "small" if cm <= SMALL_CM else "large" if cm > HUGE_CM else "medium"
    return answer if answer in SIZES else None


SIZE_ANS = {"small": "22cm 이하", "medium": "22cm 이하", "large": "22cm 넘음"}   # 11/27 v7: 웹 크기 보기 2개 (22cm 이하 / 넘음)
FOLD_ANS = {True: "접힘 · 깊은 패임 있음", False: "접힘 · 깊은 패임 없음"}


def damage_rule(cls, part, panels, size, fold=None):
    """11/20: '분석 자세히' 의 '적용 기준' 문구 — damage_level 과 같은 분기 순서 (판정에는 안 씀)."""
    g = GROUP.get(part)
    sz = "크기 '%s'" % SIZE_ANS[size] if size in SIZE_ANS else None
    if cls == "glass shatter":
        return "유리 파손은 크기와 상관없이 수리 필요"
    if cls == "tire flat":
        return "타이어 손상은 수리 필요"
    if g == "미러" and cls in ("crack", "dent"):
        return "사이드미러 깨짐 · 찌그러짐은 수리 필요"
    if cls == "lamp broken" or g == "램프":
        return "램프는 작은 손상도 수리 필요"
    if cls == "crack":
        if g == "패널":
            return "철판(패널)이 찢어지면 수리 필요"
        if g == "휠":
            return "휠 균열은 수리 필요"
        return "깨짐 · 금은 점검 권장 (구멍 · 찢어짐 · 날카로움 답이 예면 수리 필요)"
    if cls == "dent":
        if g == "휠":
            return "휠 찌그러짐은 수리 필요"
        if len(panels) >= 2:
            return "두 부위 이상에 걸친 찌그러짐 → 점검 권장"
        if fold is True:       # 11/27 v7: 6cm 크기 대신 접힘 · 깊은 패임 (금감원 2019 경미손상 유형 ③)
            return "찌그러짐 %s → 점검 권장" % FOLD_ANS[True]
        if fold is False:
            return "찌그러짐 %s → 운행 가능 (경미손상)" % FOLD_ANS[False]
        return "접힘 · 패임 답이 없는 찌그러짐 → 점검 권장"
    if cls == "scratch":
        return "긁힘은 크기와 상관없이 운행 가능"
    return "종류를 정하지 못한 손상 → 점검 권장"


def damage_level(cls, part, panels, size, lamp_big, photo_size=None, fold=None):
    """손상 하나 → (판정, 이유, 근거). size ∈ small/medium/large/None (판정용: 카드 cm 또는 운전자 답),
    photo_size = 사진 속 면적으로 본 크기 (문구에만 씀 — 찍은 거리에 따라 달라서 판정에는 안 씀),
    fold = 운전자 답 '접혀 꺾였거나 깊게 패였나요?' True/False/None (11/27 v7, 찌그러짐만)."""
    g = GROUP.get(part)
    where = PART_KO.get(part, "")
    w = " (%s)" % where if where else ""     # 11/19: 부위를 모르면 '부위 모름' 을 화면에 쓰지 않음
    if cls == "glass shatter":
        return "수리 필요", "유리 파손", LAW["glass"]
    if cls == "tire flat":
        return "수리 필요", "타이어 손상", LAW["tire"]
    if g == "미러" and cls in ("crack", "dent"):
        return "수리 필요", "사이드미러 파손", LAW["mirror"]
    if cls == "lamp broken" or g == "램프":
        # 11/19 결정: 법 기준(별표15 18) 라) '손상이 없어야') 그대로 — 램프는 크기 · 종류와 상관없이 손상이 있으면 수리 필요
        return "수리 필요", "램프 손상 (%s)" % (TYPE_KO.get(cls, cls) if cls != "lamp broken" else "깨짐"), LAW["lamp"]
    if cls == "crack":
        if g == "패널":
            return "수리 필요", "철판이 찢어짐 (날카로운 부분 가능)", LAW["sharp"]
        if g == "휠":
            return "수리 필요", "휠 균열 (공기 빠짐 위험)", LAW["wheel"]
        # 11/27 v8: '22cm 넘으면 수리 필요' 삭제 — 22cm 는 근거 없이 우리가 정한 값. 심한 깨짐은 구멍 · 찢어짐 · 날카로움 질문으로 올림
        return "점검 권장", "범퍼 깨짐 · 금" if g == "범퍼" else "깨짐 · 금", None
    if cls == "dent":
        if g == "휠":
            # 11/19 v4: 자동차규칙 제12조 ② (주행장치 각부 손상 금지) — 점검 권장 → 수리 필요
            return "수리 필요", "휠 · 타이어 찌그러짐", LAW["wheel"]
        # 11/27 v8: '22cm 넘으면 수리 필요' 삭제 — 22cm 는 근거 없이 우리가 정한 값 (6cm 는 v7 에서 삭제)
        if len(panels) >= 2:
            return "점검 권장", "여러 부위(%s)에 걸친 찌그러짐" % " · ".join(PART_KO[p] for p in panels), None
        # 11/27 v7: 6cm 크기 기준 대신 접힘 · 깊은 패임으로 나눔.
        #   근거 금감원 2019.1.21 보도자료 — 경미손상 유형 ③ '긁힘, 찍힘 등으로 도어 소재의 일부 손상(꺽임, 패임 없음)' = 차량안전에 지장이 없는 손상
        #   v8: 크기 질문을 없앴으므로 '아니오' 답만으로 운행 가능
        if fold is True:
            return "점검 권장", "접히거나 깊게 패인 찌그러짐" + w, None
        if fold is False:
            return "운행 가능", "가벼운 찍힘 (접힘 · 깊은 패임 없음)" + w, None
        # 11/19: '크기를 모름' 대신 사진상 크기로 씀 (판정은 그대로 점검 권장 — 11/27 v7: 접힘 · 패임 답이 있어야 운행 가능으로 내림)
        return "점검 권장", "사진상 %s 크기의 찌그러짐 발견" % SIZE_PHOTO_KO.get(photo_size, "중간") + w, None
    if cls == "scratch":
        # 11/19 v3: 부위를 몰라도 긁힘은 운행 가능 (램프 위인지는 램프 질문으로 확인)
        # 11/23: 크기와 상관없이 운행 가능. 긁힘으로 운행을 막는 조문 없음 (법령근거_정리 2절) + 현업 자문 '하단 스크래치는 타도 됨'.
        #        예전 '아주 넓은 긁힘 → 점검 권장' 은 찌그러짐용 22cm 기준을 같이 쓴 것이라 근거가 없었음
        return "운행 가능", "긁힘" + w, None
    return "점검 권장", "알 수 없는 손상", None


def judge(dp, parts, width, height, px2mm=None, mm_per_px=None, card_width_frac=None, answers=None):
    answers = dict(answers or {})
    if card_width_frac is not None and card_width_frac < CARD_MIN_FRAC:
        px2mm = mm_per_px = None
    scaled = px2mm is not None or bool(mm_per_px)
    out = {"level": None, "items": [], "asks": [], "notes": [], "limit": LIMIT, "retake": False}
    if not dp:
        # 11/20: 손상을 못 찾아도 '덜렁거림 · 틈' 답이 예면 수리 필요 (예전엔 답을 보기 전에 판정 불가로 끝나서 답이 무시됐음)
        if answers.get("loose") is True:
            out.update(level="수리 필요", by_answer=[ANS_SHORT["loose"]], reasons=["운전자 답: " + ASKS["loose"][0]],
                       steps=[{"t": "사진에서 손상을 찾지 못함", "lv": UNDECIDED}, {"t": "운전자 답: " + ANS_SHORT["loose"], "lv": "수리 필요"}],
                       laws=[ANSWER_LAW["loose"]], basis=BASIS, warning=WARN_BY_ANSWER,
                       summary="답해 주신 내용으로 보면 운행 전에 수리를 권해요.")
            return out
        out.update(level=UNDECIDED, retake=True,
                   summary="손상을 찾지 못했어요. 손상이 없다는 뜻은 아니에요. 손상 부위가 화면 가운데에 크게 보이게 다시 찍어 주세요.")
        if answers.get("loose") is None:
            out["asks"] = [{"id": "loose", "q": ASKS["loose"][0], "effect": ASKS["loose"][1]}]
        return out
    lv_idx, need = 0, {"loose", "noise"}
    any_certain = False
    for p in dp:
        dm = _dec(p["mask"], height, width)
        unknown_manual_part = bool(p.get("manual") and p.get("part_override") == "unknown")
        if p.get("manual"):
            # SAM 수동 손상은 자동 차량 부위 모델을 호출하거나 참조하지 않는다.
            part = p.get("part_override") if p.get("part_override") in PART_KO else None
            panels = [part] if GROUP.get(part) in ("패널", "범퍼") else []
            lamp_frac = None
        else:
            # 기존 YOLO 손상은 기존 차량 부위 모델의 자동 인식을 그대로 유지한다.
            part, panels, lamp_frac = part_of(dm, parts)
        g = GROUP.get(part)
        cm = length_cm(p["mask"], px2mm, mm_per_px) if scaled else None
        size = None                      # 11/27 v8: 6cm · 22cm 크기 기준 모두 삭제 → 크기로 판정하지 않고 크기 질문도 안 함 (cm 는 출력 참고용)
        is_lamp = p["cls"] == "lamp broken" or g == "램프"
        photo_size = ("small" if dm.mean() < PHOTO_SMALL else "large" if dm.mean() >= PHOTO_LARGE else "medium") if p["cls"] == "dent" else None
        fold = answers.get("fold") if p["cls"] == "dent" else None
        if not is_lamp and p["cls"] == "dent" and fold is None and g not in ("미러", "휠"):
            need.add("fold")                # 11/27 v7: 찌그러짐은 접힘 · 깊은 패임으로 운행 가능 / 점검 권장을 나눔
        lvl, why, law = damage_level(p["cls"], part, panels, size, None, photo_size, fold)
        rule = damage_rule(p["cls"], part, panels, size, fold)
        # 사용자 본인이 차 부위를 모른다고 한 경우, 잘못된 자동 부위를 끼워 넣거나
        # 확인 없이 '운행 가능'으로 내리지 않는다. 원래 더 높은 등급은 유지한다.
        if unknown_manual_part:
            if lvl == "운행 가능":
                lvl, why, law = "점검 권장", "차량 부위를 확인하지 못한 손상 — 점검 권장", None
            else:
                why += " (차량 부위 미확인)"
            rule += " · 차량 부위 미확인: 점검 권장 이상"
        if law:
            rule += " · " + law.split(":")[0]
        # SAM 수동 추가는 손상 클래스에 대한 AI 신뢰도가 없다.
        # 사람이 종류를 직접 확인한 입력임을 별도 표시하고 판정에서는 확인된 손상으로 취급한다.
        certain = bool(p.get("manual")) or bool(p["conf"] >= TH_REVIEW.get(p["cls"], 0.6))
        confirmed = is_lamp and answers.get("lamp_damage") is True   # 운전자가 직접 확인해 준 경우는 모델 확신과 상관없이 따름
        if lvl == "수리 필요" and not certain and not confirmed:
            # 확신 낮은 예측 하나로 '수리 필요' 를 내지 않음 (과잉 경보). '점검 권장' 아래로는 안 내림 → 위험 오류(수리 필요 → 운행 가능) 안 생김.
            lvl, why, law = "점검 권장", why + " 가능성 (확신 낮음, 확인 필요)", None
            rule += " → 확실하지 않아 점검 권장으로 낮춤"
            if is_lamp and answers.get("lamp_damage") is None:
                need.add("lamp_damage")     # 운전자 확인으로 수리 필요까지 올라갈 수 있게
        any_certain |= certain
        if g in ("램프", "범퍼") or p["cls"] == "lamp broken":
            need.add("light")
        if part in ("front_door", "rear_door"):
            need.add("door")
        # 11/19 v4 — 법령 근거가 있는 질문 (사진으로 못 보는 것)
        if p["cls"] == "crack" and lvl != "수리 필요":
            need.add("sharp")               # 자동차규칙 제19조 ⑥
            need.add("hole")                # 11/27 v7: 금감원 2016 (구멍 · 찢어짐 = 기능상 · 안전상 문제)
        if p["cls"] == "scratch" and NOTE_SCRATCH not in out["notes"]:
            out["notes"].append(NOTE_SCRATCH)   # 11/27 v7: 기아 사용자 매뉴얼 '노출된 금속 표면은 빨리 녹슬어'
        if p["cls"] == "dent" and fold is False and lvl == "운행 가능" and NOTE_FOLD_OK not in out["notes"]:
            out["notes"].append(NOTE_FOLD_OK)
        if g == "범퍼":
            need.add("plate")               # 자동차관리법 제10조
        if g == "휠" or p["cls"] == "tire flat":
            need.add("tire")                # 자동차규칙 제12조 ②
        if part == "bonnet" and p["cls"] in ("dent", "crack"):
            need.add("hood")                # 자동차규칙 제21조
        if p["cls"] in ("scratch", "dent"):
            # 11/19: 페인트(도장 벗겨짐) 질문 뺌 — 사진으로 녹 · 벗겨짐을 못 알아보고, 판정을 바꾸지 않으며, 안내 문구 근거가 없음
            if part is None and answers.get("lamp_damage") is None:
                need.add("lamp_damage")     # 부위를 모르면 램프 위 손상인지 운전자에게 확인
        out["items"].append({"type": p["cls"], "type_ko": TYPE_KO.get(p["cls"], p["cls"]), "conf": round(float(p["conf"]), 3),
                             "certain": certain, "source": "sam" if p.get("manual") else "yolo", "part": part,
                             "part_ko": "부위 미확인" if unknown_manual_part else PART_KO.get(part, ""), "panels": panels,
                             "length_cm": round(cm, 1) if cm else None, "size": size, "size_ko": SIZE_KO.get(size),
                             "lamp_frac": round(lamp_frac, 2) if lamp_frac is not None else None,
                             "level": lvl, "why": why, "law": law, "rule": rule})
        lv_idx = max(lv_idx, LEVELS.index(lvl))
    reasons = [it["why"] for it in out["items"] if LEVELS.index(it["level"]) == lv_idx]
    # 11/20: 판정 과정 ('분석 자세히') — 손상별 판정 → 여러 개 · 긴 긁힘 → 운전자 답 순서로 판정이 정해진 길
    steps = [{"t": "손상 %d곳 중 가장 심한 판정" % len(out["items"]), "lv": LEVELS[lv_idx]}]
    # 11/23: 크기 답 때문에 손상 판정이 올라갔으면 그것도 '운전자 답' 으로 보여 줌 (예전엔 카드에 이유가 안 보였음)
    size_raise = None                # 11/27 v8: 크기 질문 없음 → 아래는 안 쓰임
    if False and answers.get("size") in SIZES and not scaled:
        base = judge(dp, parts, width, height, answers={k: v for k, v in answers.items() if k != "size"})
        b0 = base["steps"][0]["lv"]
        if lv_idx > LEVELS.index(b0):
            size_raise = ("가장 긴 길이 " + SIZE_ANS[answers["size"]], lv_idx)
            steps = [{"t": steps[0]["t"], "lv": b0}, {"t": "운전자 답: " + size_raise[0], "lv": LEVELS[lv_idx]}]
    # 여러 개: 확신 넘는 찌그러짐 · 긁힘이 MANY 개 이상이면 최소 점검 권장
    # 11/23 v6: 긁힘만 여러 개면 운행 가능 그대로 (긁힘은 크기 · 개수와 상관없이 운행 가능). 확실한 찌그러짐이 하나라도 있을 때만 적용
    n_many = sum(1 for it in out["items"] if it["certain"] and it["type"] in ("dent", "scratch"))
    n_dent = sum(1 for it in out["items"] if it["certain"] and it["type"] == "dent")
    if n_many >= MANY and n_dent >= 1 and lv_idx < 1:
        lv_idx = 1; reasons = ["찌그러짐 · 긁힘이 여러 개 (%d개)" % n_many]
        steps.append({"t": "확실한 찌그러짐 · 긁힘이 %d개 (%d개 이상이면 점검 권장)" % (n_many, MANY), "lv": LEVELS[1]})
    # 긴 긁힘 (축척 있을 때만)
    # 11/23: 긁힘은 크기와 상관없이 운행 가능으로 바꾸면서 끔 (웹은 카드 축척을 안 써서 원래도 안 쓰이던 규칙)
    long_sc = []
    if long_sc and lv_idx < 1:
        lv_idx = 1; reasons = ["긴 긁힘 (%.0fcm, 30cm 넘음)" % max(it["length_cm"] for it in long_sc)]
        steps.append({"t": "긴 긁힘 %.0fcm (30cm 넘으면 점검 권장)" % max(it["length_cm"] for it in long_sc), "lv": LEVELS[1]})
    # 11/19: 확실한 손상이 하나도 없으면 판정은 그대로 두고 경고만 붙임 (차 사고가 아닌 사진 · 멀쩡한 차 대비).
    #        거절 방식은 진짜 사고 사진을 너무 많이 걸러서 안 씀 — results/experiments/input_gate_eval.json
    #        (예전 v3 의 '가벼운 손상만 · 확신 낮음' 안내도 이 경고로 합침)
    photo_idx = lv_idx              # 11/20: 사진만으로 낸 판정 (운전자 답 반영 전)
    ans_lv = (("loose", 2), ("light", 2), ("lamp_damage", 2), ("sharp", 2), ("hole", 2), ("plate", 2), ("tire", 2), ("hood", 2),
              ("door", 2), ("noise", 1))
    for k, lvl in ans_lv:
        if answers.get(k) is True and lvl > lv_idx:
            lv_idx = lvl; reasons = ["운전자 답: " + ASKS[k][0]]
            steps.append({"t": "운전자 답: " + ANS_SHORT[k], "lv": LEVELS[lvl]})
        elif answers.get(k) is True and lvl == lv_idx:
            reasons.append("운전자 답: " + ASKS[k][0])
    # 11/20: 운전자 답 때문에 판정이 올라갔으면 그 답을 카드에 보여 주고, 요약 · 경고 문구도 답 기준으로 바꿈
    #        (사진 손상 개수 상자는 사진 결과만 세므로, 이게 없으면 '수리 필요 0곳' 인데 판정은 수리 필요로 보임)
    by_answer = [ANS_SHORT[k] for k, lvl in ans_lv if answers.get(k) is True and lvl == lv_idx] if lv_idx > photo_idx else []
    if size_raise and size_raise[1] == lv_idx:
        by_answer = [size_raise[0]] + by_answer
    out["by_answer"] = by_answer
    out["warning"] = (WARN_BY_ANSWER if by_answer else WARN_UNSURE) if not any_certain else None
    out["steps"] = steps
    out["note_refs"] = [NOTE_REF[n] for n in out["notes"] if n in NOTE_REF]
    out["level"] = LEVELS[lv_idx]
    out["reasons"] = list(dict.fromkeys(reasons))
    laws = {it["law"] for it in out["items"] if it["law"] and LEVELS.index(it["level"]) == lv_idx}
    if lv_idx == 2:
        laws |= {ANSWER_LAW[k] for k in ANSWER_LAW if answers.get(k) is True}
    out["laws"] = sorted(laws)
    # 11/27 v7: 운행 금지 법 조문은 법령 근거가 있는 수리 필요일 때만 (구멍 · 찢어짐 답만으로 수리 필요면 금감원 기준만 보여 줌)
    out["basis"] = BASIS if lv_idx == 2 and (laws - set(REF.values())) else []
    order = ["loose", "light", "lamp_damage", "sharp", "hole", "plate", "tire", "hood", "door", "fold", "noise"]   # v8: size 뺌
    # 수리 필요면 크기 · 소리 · 도장 질문은 판정을 못 바꾸므로 뺌. 11/19 v4: '소리' 는 법령 근거가 없고 점검 권장까지만 올리므로 운행 가능일 때만 물음
    # 11/19 v4: 이미 수리 필요면 어떤 답도 판정을 바꾸지 못하므로 질문 없이 바로 결과
    skip = set(ASKS) if lv_idx == 2 else ({"noise"} if lv_idx >= 1 else set())
    out["asks"] = [{"id": k, "q": ASKS[k][0], "effect": ASKS[k][1]} for k in order
                   if k in need and answers.get(k) is None and k not in skip]
    out["summary"] = {"운행 가능": "외관상 운행에 지장이 없어 보여요.",
                      "점검 권장": "당장 위험해 보이진 않지만 정비소에서 확인을 권해요.",
                      "수리 필요": "안전과 관련된 손상이 보여요. 운행 전에 수리를 권해요."}[out["level"]]
    if by_answer:
        out["summary"] = {"점검 권장": "답해 주신 내용으로 보면 정비소에서 확인을 권해요.",
                          "수리 필요": "답해 주신 내용으로 보면 운행 전에 수리를 권해요."}[out["level"]]
    return out


# ── 사진 → 판정 (웹 · 확인용) ───────────────────────────────────────────────────────────────────
_part_model = None
PART_WEIGHTS = "aihubpart_v8s_640_last"


def part_preds(img):
    global _part_model
    import cv2
    from ultralytics import YOLO
    from paths import MODELS
    if _part_model is None:
        _part_model = YOLO(os.path.join(MODELS, PART_WEIGHTS + ".pt"))
    H, W = img.shape[:2]
    r = _part_model.predict(img, imgsz=640, conf=LAMP_CONF, verbose=False, device="cpu")[0]
    out = []
    if r.masks is not None:
        for c, cf, xy in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.masks.xy):
            if len(xy) >= 3:
                m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(xy).astype(np.int32)], 1)
                out.append((_part_model.names[c], float(cf), m.astype(bool)))
    return out


def run(path, answers=None, card=True, mm_per_px=None):
    import run_photo as rp
    img = rp.imread(path)
    preds = rp.ensemble(rp.member_preds(img))
    if rp.REFINE:
        preds = rp.refine_small(img, preds)
    dp = rp.to_decide_preds(img, preds)
    px2mm = frac = corners = None
    if card and mm_per_px is None:
        px2mm, frac, corners = rp.find_card(img)
        if corners is not None:
            dp = rp.drop_on_card(img, dp, corners)
    res = judge(dp, part_preds(img), img.shape[1], img.shape[0], px2mm=px2mm, mm_per_px=mm_per_px, card_width_frac=frac, answers=answers)
    return img, dp, res


if __name__ == "__main__":
    import json, argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("--no-card", action="store_true")
    for k in ASKS:
        ap.add_argument("--" + k.replace("_", "-"), choices=SIZES if k == "size" else ["yes", "no"])
    a = ap.parse_args()
    ans = {k: (getattr(a, k) if k == "size" else None if getattr(a, k) is None else getattr(a, k) == "yes") for k in ASKS}
    sys.stdout.reconfigure(encoding="utf-8")
    _, _, res = run(a.photo, ans, card=not a.no_card)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
