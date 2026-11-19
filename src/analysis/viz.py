# -*- coding: utf-8 -*-
"""정답과 예측을 나란히 그린다. 왼쪽 정답, 오른쪽 예측."""
import json, os, collections
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
IMG = IMAGES["test"]
OUT = FIGURES; os.makedirs(OUT, exist_ok=True)

COLOR = {"dent": (255, 170, 0), "scratch": (0, 170, 255), "crack": (255, 40, 40),
         "glass shatter": (140, 80, 255), "lamp broken": (0, 220, 140),
         "tire flat": (255, 0, 200)}
def norm(n): return n.replace("_", " ").strip().lower()

gt = json.load(open(os.path.join(ANN, "instances_test2017.json"), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in gt["categories"]}
byname = {im["file_name"]: im for im in gt["images"]}
anns = collections.defaultdict(list)
for a in gt["annotations"]:
    anns[a["image_id"]].append(a)

# 보여줄 사진 — 각각 다른 문제를 드러내는 것들
PICKS = [
    ("000042.jpg", "인스턴스 12개, 4종 혼합 — 부품 수를 얼마나 놓치나"),
    ("000905.jpg", "큰 dent — 면적 과소추정으로 등급이 심각→중간"),
    ("000550.jpg", "crack 3개, 아주 작음 — 경계를 그을 수 있나"),
    ("002707.jpg", "인스턴스 8개 — 부품 수 오차"),
    ("000090.jpg", "glass shatter — 쉬운 클래스"),
    ("002810.jpg", "crack 1개, 면적 0.3% — 극소형"),
]

try:
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 22)
    small = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 17)
except Exception:
    font = small = ImageFont.load_default()

model = YOLO(WEIGHTS["yolo11x"])

for fn, why in PICKS:
    p = os.path.join(IMG, fn)
    if not os.path.exists(p):
        print("없음:", fn); continue
    base = Image.open(p).convert("RGB")
    W, H = base.size

    # ── 왼쪽: 정답 ──
    left = base.copy()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    im = byname[fn]
    for a in anns[im["id"]]:
        c = cats[a["category_id"]]; col = COLOR[c]
        for seg in a.get("segmentation", []):
            if isinstance(seg, list) and len(seg) >= 6:
                pts = [(seg[i], seg[i+1]) for i in range(0, len(seg) - 1, 2)]
                d.polygon(pts, fill=col + (90,), outline=col + (255,))
    left = Image.alpha_composite(left.convert("RGBA"), ov).convert("RGB")

    # ── 오른쪽: 예측 ──
    r = model.predict(p, imgsz=1280, conf=0.25, verbose=False, device="cpu")[0]
    right = Image.fromarray(r.plot(labels=True, boxes=True, conf=True)[:, :, ::-1])

    # ── 합치기 ──
    pad, hdr = 12, 46
    canvas = Image.new("RGB", (W * 2 + pad * 3, H + hdr + pad * 2 + 34), (28, 32, 38))
    canvas.paste(left, (pad, hdr))
    canvas.paste(right, (W + pad * 2, hdr))
    dc = ImageDraw.Draw(canvas)
    dc.text((pad, 10), "%s — %s" % (fn, why), font=small, fill=(230, 235, 240))
    dc.text((pad, hdr - 2 + H + 8), "정답 (사람이 표시한 것)", font=font, fill=(120, 220, 180))
    dc.text((W + pad * 2, hdr - 2 + H + 8), "모델 예측", font=font, fill=(240, 150, 90))

    o = os.path.join(OUT, "cmp_" + fn.replace(".jpg", ".png"))
    canvas.save(o, quality=90)
    print("저장:", o, canvas.size)
print("\n완료")
