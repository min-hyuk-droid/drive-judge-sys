# -*- coding: utf-8 -*-
"""인스턴스 분할 라벨 vs SOD 라벨이 어떻게 다른지 직접 만들어 비교한다.

논문 III-B: SOD용 데이터는 인스턴스 분할 어노테이션에서 카테고리 정보를 지우고
대상은 흰색(255), 배경은 검정(0)으로 칠한 이진 맵이다. 그대로 재현한다.
"""
import json, os, collections
from PIL import Image, ImageDraw, ImageFont

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
OUT = FIGURES; os.makedirs(OUT, exist_ok=True)
FN = "000042.jpg"          # 12개 인스턴스, 4종 혼합 — 차이가 잘 드러남

j = json.load(open(os.path.join(ANN, "instances_test2017.json"), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in j["categories"]}
im_rec = next(x for x in j["images"] if x["file_name"] == FN)
anns = [a for a in j["annotations"] if a["image_id"] == im_rec["id"]]
W, H = im_rec["width"], im_rec["height"]

COLOR = {"dent": (255, 170, 0), "scratch": (0, 170, 255), "crack": (255, 40, 40),
         "glass shatter": (140, 80, 255), "lamp broken": (0, 220, 140), "tire flat": (255, 0, 200)}

base = Image.open(os.path.join(IMAGES["test"], FN)).convert("RGB")

# ── (1) 인스턴스 분할 라벨 — 유형별 색, 개체별로 구분 ──
inst = base.copy()
ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
for a in anns:
    col = COLOR[cats[a["category_id"]]]
    for seg in a["segmentation"]:
        pts = [(seg[i], seg[i+1]) for i in range(0, len(seg) - 1, 2)]
        d.polygon(pts, fill=col + (110,), outline=col + (255,))
inst = Image.alpha_composite(inst.convert("RGBA"), ov).convert("RGB")

# ── (2) SOD 라벨 — 클래스 지우고 흑백 한 장 ──
sod = Image.new("L", (W, H), 0)
d2 = ImageDraw.Draw(sod)
for a in anns:
    for seg in a["segmentation"]:
        pts = [(seg[i], seg[i+1]) for i in range(0, len(seg) - 1, 2)]
        d2.polygon(pts, fill=255)
sod = sod.convert("RGB")

try:
    F1 = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 24)
    F2 = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 17)
except Exception:
    F1 = F2 = ImageFont.load_default()

pad, hdr, foot = 12, 44, 62
canvas = Image.new("RGB", (W * 2 + pad * 3, H + hdr + foot), (28, 32, 38))
canvas.paste(inst, (pad, hdr)); canvas.paste(sod, (W + pad * 2, hdr))
dc = ImageDraw.Draw(canvas)
kinds = collections.Counter(cats[a["category_id"]] for a in anns)
dc.text((pad, 11), "%s — 같은 사진, 라벨 두 종류" % FN, font=F2, fill=(230, 235, 240))
dc.text((pad, hdr + H + 8), "인스턴스 분할 라벨 (YOLO·DCN+ 가 배우는 것)", font=F1, fill=(120, 220, 180))
dc.text((pad, hdr + H + 36), "유형 %d종 · 개체 %d개 — 색이 유형, 덩어리가 개체"
        % (len(kinds), len(anns)), font=F2, fill=(160, 170, 182))
dc.text((W + pad * 2, hdr + H + 8), "SOD 라벨 (SGL-KRN 등이 배우는 것)", font=F1, fill=(240, 150, 90))
dc.text((W + pad * 2, hdr + H + 36), "유형 없음 · 개체 구분 없음 — 손상이냐 아니냐만",
        font=F2, fill=(160, 170, 182))

p = os.path.join(OUT, "sod_vs_instance.png")
canvas.save(p)
print("저장:", p, canvas.size)
print("이 사진의 정답:", dict(kinds), "· 인스턴스", len(anns), "개")
print("SOD 라벨에서는 위 정보가 전부 사라지고 흰 영역 하나로 합쳐진다")
