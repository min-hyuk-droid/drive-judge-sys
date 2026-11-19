# -*- coding: utf-8 -*-
"""운행 판정 모듈 — 사진 한 장 (+ 운전자 답) → 운행 가능 / 점검 권장 / 수리 필요 / 판정 불가

기준 문서  docs/analysis/판정규칙_정의서_초안.txt (11/18 결정 반영). 숫자는 정답 200장을 보기 전에 정함 (판정정답_200장_절차.txt 5절).
원칙      안전 쪽. '운행 가능' 은 (1) 모든 손상이 경미하고 (2) 부위를 알고 (3) 확신 문턱값(decide.TH_REVIEW)을 넘는 손상이 있을 때만.
          '수리 필요' 는 확신 문턱값을 넘는 손상으로만 냄. 확신 낮은 심한 손상은 '점검 권장 + 확인 필요' (운행 가능으로는 안 내림).
          여러 손상이면 가장 심한 판정. 손상을 못 찾으면 '손상 없음' 이 아니라 판정 불가(다시 찍기).
부위      부위 모델 aihubpart_v8s_640_last. 손상 마스크와 가장 많이 겹치는 부위(신뢰도 0.25),
          단 신뢰도 0.10 이상 램프가 손상 면적의 10% 넘게 덮으면 램프 (부위모델_사전등록.txt 램프 보완 규칙, 검증 3% 에서 고름).
크기      찌그러짐: 카드 축척이 있으면 최대 길이 cm (decide.length_cm, ±50%), 6cm 초과 = 큼.
          축척이 없으면 운전자 답 "신용카드 짧은 쪽(약 5cm)보다 큰가요?" 로 대신함. 둘 다 없으면 크기 모름 → 점검 권장.
입력      judge(dp, parts, width, height, px2mm=None, mm_per_px=None, card_width_frac=None, answers=None)
          dp    = run_photo 의 [{"cls", "conf", "mask"(RLE)}] (표시 문턱값 넘은 것)
          parts = [(부위 이름, 신뢰도, HxW 0/1 마스크)]
          answers = {"loose", "light", "noise", "door", "paint", "dent_big"} 값은 True / False / None(모름)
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
DENT_BIG_CM = 6.0            # 실무 기준선 (decide.SIZE_LIMIT_CM, 등급체계 사전등록)
MULTI_FRAC = 0.20            # 한 손상이 패널 두 개 이상을 각각 이 비율 넘게 덮으면 '여러 부위' (정하고 씀, 튜닝 안 함)

# ── 11/18 결정 대기 항목 (정답 200장 판정과 기준 문서가 어긋난 곳) ───────────────────────────
BIG_DENT_LEVEL = "점검 권장"   # 결정 1: 크게 찌그러진 패널 · 범퍼. 지금 문서 = 점검 권장, 사용자 판정 경향 = 수리 필요
PAINT_RAISES = True           # 결정 2: 도장 벗겨짐 답 '예' 면 점검 권장으로 올림. 지금 문서 = 올림, 추천 = 안 올리고 안내만
# ────────────────────────────────────────────────────────────────────────────────────────────────

LAW = {"lamp": "자동차관리법 시행규칙 별표15 18) 라) 등화장치는 손상이 없어야 함",
       "mirror": "별표15 후사경: 좌·우 및 뒤쪽 상황을 확인할 수 있어야 함",
       "tire": "별표15 타이어: 공기압이 적정해야 함",
       "sharp": "별표15 12) 라) 차체에 예리하게 각지거나 돌출된 부분이 없어야 함",
       "deform": "별표15 12) 가) 차체 변형이 없어야 함",
       "glass": "유리 파손 기준 문서 미확인 — 시야 안전을 위해 수리 필요로 둠"}
ASKS = {"loose": ("범퍼나 부품이 덜렁거리거나 차체와 틈이 벌어졌나요?", "예 → 수리 필요"),
        "light": ("라이트 · 방향지시등이 깨졌거나 켜지지 않나요?", "예 → 수리 필요"),
        "door": ("문이 정상적으로 열리고 닫히나요? (아니오면 '예' 선택)", "예 → 수리 필요"),
        "noise": ("주행 중 덜컹거리거나 바람 소리가 나나요?", "예 → 점검 권장 이상"),
        "dent_big": ("찌그러진 부분이 신용카드 짧은 쪽(약 5cm)보다 큰가요?", "크기 판단에 씀"),
        "paint": ("페인트가 벗겨져 다른 색(흰색 · 회색 바탕, 금속, 녹)이 보이나요?", "녹 방지 안내")}
LIMIT = "외관 사진으로만 본 판정입니다. 프레임 · 하체 · 엔진 · 센서 내부는 보지 못하니, 사고 직후라면 정비소 점검을 권합니다."


def _dec(m, h, w):
    return mu.decode(m).astype(bool) if isinstance(m, dict) else np.asarray(m, bool)


def part_of(dm, parts):
    """손상 마스크 → (부위, 겹친 패널 목록). 램프 보완 규칙 먼저."""
    area = max(int(dm.sum()), 1)
    ov = [(n, cf, float((pm & dm).sum()) / area) for n, cf, pm in parts]
    lam = [(n, c) for n, cf, c in ov if GROUP[n] == "램프" and cf >= LAMP_CONF and c > LAMP_FRAC]
    if lam:
        part = max(lam, key=lambda t: t[1])[0]
    else:
        ok = [(n, c) for n, cf, c in ov if cf >= PART_CONF and c > 0]
        part = max(ok, key=lambda t: t[1])[0] if ok else None
        if part is None:    # 묶음 대체: 0.10 이상 후보가 모두 같은 묶음이면 그 묶음 (검증 3% 못 정함 1.06 → 0.72%, 묶음 +0.25)
            lo = [(n, c) for n, cf, c in ov if cf >= LAMP_CONF and c > 0]
            if lo and len({GROUP[n] for n, _ in lo}) == 1:
                part = max(lo, key=lambda t: t[1])[0]
    panels = sorted({n for n, cf, c in ov if cf >= PART_CONF and c > MULTI_FRAC and GROUP[n] in ("패널", "범퍼")})
    return part, panels


def damage_level(cls, part, panels, size, answers):
    """손상 하나 → (판정, 이유, 근거). size = '큼' / '작음' / None(모름)."""
    g = GROUP.get(part)
    if cls == "glass shatter":
        return "수리 필요", "유리 파손", LAW["glass"]
    if cls == "tire flat":
        return "수리 필요", "타이어 손상", LAW["tire"]
    if cls == "lamp broken" or (g == "램프" and cls in ("crack", "dent")):
        return "수리 필요", "램프 파손", LAW["lamp"]
    if g == "미러" and cls in ("crack", "dent"):
        return "수리 필요", "사이드미러 파손", LAW["mirror"]
    if cls == "crack":
        if g == "패널":
            return "수리 필요", "철판이 찢어짐 (날카로운 부분 가능)", LAW["sharp"]
        if g == "휠":
            return "수리 필요", "휠 균열 (공기 빠짐 위험)", LAW["tire"]
        return "점검 권장", "범퍼 깨짐 · 금" if g == "범퍼" else "깨짐 (부위 불명확)", None
    if cls == "dent":
        if len(panels) >= 2:
            return "수리 필요", "여러 부위(%s)에 걸친 찌그러짐" % " · ".join(PART_KO[p] for p in panels), LAW["deform"]
        if g == "휠":
            return "점검 권장", "휠 찌그러짐", None
        if g is None:
            return "점검 권장", "찌그러짐 (부위를 못 정함)", None
        if size == "큼":
            return BIG_DENT_LEVEL, "큰 찌그러짐 (%s)" % PART_KO[part], LAW["deform"] if BIG_DENT_LEVEL == "수리 필요" else None
        if size == "작음":
            return "운행 가능", "작은 찌그러짐 (%s)" % PART_KO[part], None
        return "점검 권장", "찌그러짐 크기를 모름 (%s)" % PART_KO[part], None
    if cls == "scratch":
        if g == "램프":
            return "점검 권장", "램프 긁힘 (빛이 새거나 흐려지는지 확인)", None
        if g is None:
            return "점검 권장", "긁힘 (부위를 못 정함)", None
        if PAINT_RAISES and answers.get("paint") is True:
            return "점검 권장", "도장 벗겨짐 (%s, 녹 진행 가능)" % PART_KO[part], None
        return "운행 가능", "긁힘 (%s)" % PART_KO[part], None
    return "점검 권장", "알 수 없는 손상", None


def judge(dp, parts, width, height, px2mm=None, mm_per_px=None, card_width_frac=None, answers=None):
    answers = dict(answers or {})
    if card_width_frac is not None and card_width_frac < CARD_MIN_FRAC:
        px2mm = mm_per_px = None
    out = {"level": None, "items": [], "asks": [], "limit": LIMIT, "retake": False}
    if not dp:
        out.update(level=UNDECIDED, retake=True,
                   summary="손상을 찾지 못했어요. 손상이 없다는 뜻은 아니에요. 손상 부위가 화면 가운데에 크게 보이게 다시 찍어 주세요.")
        out["asks"] = [{"id": "loose", "q": ASKS["loose"][0], "effect": ASKS["loose"][1]}]
        return out
    lv_idx, need = 0, set(["loose", "noise"])
    any_certain = False
    for p in dp:
        dm = _dec(p["mask"], height, width)
        part, panels = part_of(dm, parts)
        size = cm = None
        if p["cls"] == "dent":
            cm = length_cm(p["mask"], px2mm, mm_per_px) if (px2mm is not None or mm_per_px) else None
            if cm:
                size = "큼" if cm > DENT_BIG_CM else "작음"
            elif answers.get("dent_big") is not None:
                size = "큼" if answers["dent_big"] else "작음"
            else:
                need.add("dent_big")
        lvl, why, law = damage_level(p["cls"], part, panels, size, answers)
        certain = bool(p["conf"] >= TH_REVIEW.get(p["cls"], 0.6))
        if lvl == "수리 필요" and not certain:
            # 확신 낮은 예측 하나로 '수리 필요' 를 내지 않음 (과잉 경보). 대신 '점검 권장' 아래로는 안 내림 → 위험 오류(수리 필요 → 운행 가능)는 안 생김.
            # 운전자 질문(라이트 · 덜렁거림)에 '예' 면 다시 수리 필요로 올라감.
            lvl, why, law = "점검 권장", why + " 가능성 (확신 낮음, 확인 필요)", None
        any_certain |= certain
        g = GROUP.get(part)
        if g in ("램프", "범퍼") or p["cls"] == "lamp broken":
            need.add("light")
        if part in ("front_door", "rear_door"):
            need.add("door")
        if p["cls"] in ("scratch", "dent"):
            need.add("paint")
        out["items"].append({"type": p["cls"], "type_ko": TYPE_KO.get(p["cls"], p["cls"]), "conf": round(float(p["conf"]), 3),
                             "certain": certain, "part": part, "part_ko": PART_KO.get(part, "부위 모름"),
                             "panels": panels, "length_cm": round(cm, 1) if cm else None, "size": size,
                             "level": lvl, "why": why, "law": law})
        lv_idx = max(lv_idx, LEVELS.index(lvl))
    reasons = [it["why"] for it in out["items"] if LEVELS.index(it["level"]) == lv_idx]
    if lv_idx == 0 and not any_certain:
        lv_idx = 1; reasons = ["손상을 확실하게 알아보지 못함 (확신 낮음)"]
    # 운전자 답 반영
    for k, lvl in (("loose", 2), ("light", 2), ("door", 2), ("noise", 1)):
        if answers.get(k) is True and lvl > lv_idx:
            lv_idx = lvl; reasons = ["운전자 답: " + ASKS[k][0]]
        elif answers.get(k) is True and lvl == lv_idx:
            reasons.append("운전자 답: " + ASKS[k][0])
    out["level"] = LEVELS[lv_idx]
    out["reasons"] = list(dict.fromkeys(reasons))
    out["laws"] = sorted({it["law"] for it in out["items"] if it["law"] and LEVELS.index(it["level"]) == lv_idx})
    order = ["loose", "light", "door", "dent_big", "noise", "paint"]
    out["asks"] = [{"id": k, "q": ASKS[k][0], "effect": ASKS[k][1]} for k in order
                   if k in need and answers.get(k) is None and not (lv_idx == 2 and k in ("noise", "dent_big", "paint"))]
    out["summary"] = {"운행 가능": "외관상 운행에 지장이 없어 보여요.",
                      "점검 권장": "당장 위험해 보이진 않지만 정비소에서 확인을 권해요.",
                      "수리 필요": "안전과 관련된 손상이 보여요. 운행 전에 수리를 권해요."}[out["level"]]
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
        ap.add_argument("--" + k.replace("_", "-"), choices=["yes", "no"])
    a = ap.parse_args()
    ans = {k: (None if getattr(a, k) is None else getattr(a, k) == "yes") for k in ASKS}
    sys.stdout.reconfigure(encoding="utf-8")
    _, _, res = run(a.photo, ans, card=not a.no_card)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
