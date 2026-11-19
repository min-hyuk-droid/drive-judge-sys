# -*- coding: utf-8 -*-
"""부품을 어디까지 특정할 수 있는지 확인.

KAPA 조회에는 (부품분류, 부품)이 필요하다.
우리 모델은 손상 유형만 준다. 그 사이를 무엇으로 메울 수 있는지 본다.
  - 부품분류는 유형에서 바로 나오는가
  - 부품(전/후, 좌/우)은 마스크 위치나 촬영각도로 좁혀지는가
"""
import json, os, collections
import numpy as np
import pandas as pd

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)

# ── KAPA 분류 체계 ────────────────────────────────────────
arr = json.load(open(os.path.join(EXTERNAL, "kapa_part_taxonomy.json"), encoding="utf-8"))["data"]
by = collections.defaultdict(list)
for x in arr:
    by[x.get("parent")].append(x)
roots = [x for x in arr if not x.get("parent")]
def ko(t): return (t or "").split("*^/!*")[0]

print("=" * 72)
print("1. KAPA 부품분류 — 우리 유형이 어디에 속하는가")
print("=" * 72)
for r in roots:
    kids = by[r["_id"]]
    names = [ko(k["text"]) for k in kids]
    hit_glass = [n for n in names if "유리" in n]
    hit_lamp = [n for n in names if "등" in n and "등화" not in n]
    print()
    print("[%s] 하위 %d개" % (ko(r["text"]), len(kids)))
    if hit_glass: print("   유리 관련: %s" % ", ".join(hit_glass[:10]))
    if hit_lamp: print("   등화 관련: %s" % ", ".join(hit_lamp[:12]))

print()
print("=" * 72)
print("2. 등화 세부 품목 — 우리가 골라야 할 후보 수")
print("=" * 72)
lampcat = [r for r in roots if "등" in ko(r["text"])]
for r in lampcat:
    kids = [ko(k["text"]) for k in by[r["_id"]]]
    print("   [%s] %d개" % (ko(r["text"]), len(kids)))
    for i in range(0, len(kids), 4):
        print("      " + " · ".join("%-16s" % k for k in kids[i:i+4]))

# ── 위치로 좁혀지는가 ─────────────────────────────────────
print()
print("=" * 72)
print("3. 마스크 위치로 좌/우를 구분할 수 있는가")
print("=" * 72)
gt = json.load(open(os.path.join(ANN, "instances_test2017.json"), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in gt["categories"]}
imgs = {im["id"]: im for im in gt["images"]}
rec = []
for a in gt["annotations"]:
    im = imgs[a["image_id"]]
    x, y, w_, h_ = a["bbox"]
    rec.append(dict(cls=cats[a["category_id"]], file=im["file_name"],
                    cx=(x + w_/2) / im["width"], cy=(y + h_/2) / im["height"],
                    rel=a["area"] / (im["width"] * im["height"])))
df = pd.DataFrame(rec)
for c in ["glass shatter", "lamp broken"]:
    s = df[df.cls == c]
    print()
    print("[%s] %d건" % (c, len(s)))
    print("   가로 중심 위치 — 중앙값 %.2f · 25%% %.2f · 75%% %.2f"
          % (s.cx.median(), s.cx.quantile(.25), s.cx.quantile(.75)))
    left = (s.cx < 0.4).mean() * 100; mid = ((s.cx >= 0.4) & (s.cx <= 0.6)).mean() * 100
    right = (s.cx > 0.6).mean() * 100
    print("   좌측(<0.4) %.0f%% · 중앙(0.4~0.6) %.0f%% · 우측(>0.6) %.0f%%" % (left, mid, right))
    print("   -> 중앙에 걸친 비율이 높으면 좌/우 판정이 어렵다")

# ── 촬영각도로 전/후가 갈리는가 ───────────────────────────
print()
print("=" * 72)
print("4. 촬영각도를 알면 전/후가 갈리는가")
print("=" * 72)
meta = pd.read_excel(os.path.join(ANN, "image_info.xlsx"))
meta.columns = [c.strip() for c in meta.columns]
ang = dict(zip(meta.file_name, meta["shooting angle"]))
for c in ["glass shatter", "lamp broken"]:
    s = df[df.cls == c].copy()
    s["angle"] = s.file.map(ang)
    vc = s.angle.value_counts(dropna=False)
    print()
    print("[%s] 촬영각도 분포" % c)
    for k, v in vc.items():
        print("   %-10s %4d건  %5.1f%%" % (str(k), v, v / len(s) * 100))
    print("   -> front/rear 가 섞여 있으면 각도를 물어야 전/후가 정해진다")
