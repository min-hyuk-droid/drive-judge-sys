# -*- coding: utf-8 -*-
"""
CarDD 어노테이션 면적 분포 확인.

묻는 것
  1. 배포본이 논문과 같은 분할인가 (2816/810/374) — 진위 확인
  2. 논문의 크기 3분류(128^2, 256^2)로 잘랐을 때 논문 보고치와 일치하는가
  3. 클래스별 면적이 겹치는가 — crack과 scratch가 면적으로 구분되는가
  4. 절대 픽셀 면적 대신 이미지 대비 비율을 쓰면 등급이 얼마나 달라지는가
  5. 이미지당 인스턴스 수 = 청구 부품 수 분포
"""
import json, os
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
M = ANN

S_TH = 128 ** 2   # 16,384
L_TH = 256 ** 2   # 65,536

def load(split):
    with open(os.path.join(M, "instances_%s2017.json" % split), encoding="utf-8") as f:
        return json.load(f)

def line(c="-", n=74):
    print(c * n)

data = {s: load(s) for s in ["train", "val", "test"]}

# ---------- 1. 분할 진위 ----------
line("=")
print("1. 분할 크기 — 논문 기술과 대조")
line()
PAPER = {"train": 2816, "val": 810, "test": 374}
ok = True
for s in ["train", "val", "test"]:
    n_img = len(data[s]["images"])
    n_ann = len(data[s]["annotations"])
    mark = "일치" if n_img == PAPER[s] else "불일치"
    if n_img != PAPER[s]:
        ok = False
    print("  %-6s 이미지 %5d (논문 %4d) %s · 인스턴스 %6d"
          % (s, n_img, PAPER[s], mark, n_ann))
tot_img = sum(len(data[s]["images"]) for s in data)
tot_ann = sum(len(data[s]["annotations"]) for s in data)
print("  %-6s 이미지 %5d (논문 4000)   · 인스턴스 %6d (논문 9000+)" % ("합계", tot_img, tot_ann))
print("  => 배포본 진위:", "논문과 동일한 분할" if ok else "분할이 다름! 주의")

cats = {c["id"]: c["name"] for c in data["train"]["categories"]}
print("  카테고리:", [cats[k] for k in sorted(cats)])

# ---------- 전체 인스턴스 취합 ----------
rows = []   # (split, cat, area, img_area, w, h)
for s in data:
    imginfo = {im["id"]: (im["width"], im["height"]) for im in data[s]["images"]}
    for a in data[s]["annotations"]:
        w, h = imginfo[a["image_id"]]
        rows.append((s, cats[a["category_id"]], float(a["area"]), float(w * h)))

area = np.array([r[2] for r in rows])
imgarea = np.array([r[3] for r in rows])
cls = np.array([r[1] for r in rows])
CLASSES = [cats[k] for k in sorted(cats)]

# ---------- 2. 크기 3분류 ----------
line("=")
print("2. 논문 크기 기준으로 자른 결과 (small <128^2, medium, large >256^2)")
line()
sml = np.where(area < S_TH, "small", np.where(area > L_TH, "large", "medium"))
print("  전체 %d 인스턴스" % len(area))
PAPER_SML = {"small": 38.6, "medium": 32.6, "large": 28.8}
for k in ["small", "medium", "large"]:
    p = (sml == k).mean() * 100
    print("    %-7s %6d  %5.1f%%   (논문 %4.1f%%)  차이 %+.1f%%p"
          % (k, (sml == k).sum(), p, PAPER_SML[k], p - PAPER_SML[k]))

line()
print("  클래스별 small/medium/large 비율")
print("    %-14s %7s %8s %8s %8s" % ("클래스", "n", "small", "medium", "large"))
for c in CLASSES:
    m = cls == c
    if m.sum() == 0:
        continue
    print("    %-14s %7d %7.1f%% %7.1f%% %7.1f%%"
          % (c, m.sum(),
             (sml[m] == "small").mean() * 100,
             (sml[m] == "medium").mean() * 100,
             (sml[m] == "large").mean() * 100))
print()
print("  논문 Fig.5(b) 기술: dent >35%%, scratch >45%%, crack >90%% 가 small")

# ---------- 3. 클래스별 면적 분포 ----------
line("=")
print("3. 클래스별 면적 분포 (픽셀)  — 등급이 클래스와 얼마나 얽혀 있는가")
line()
print("    %-14s %8s %9s %9s %9s %9s" % ("클래스", "n", "중앙값", "25%", "75%", "최대"))
for c in CLASSES:
    a = area[cls == c]
    if len(a) == 0:
        continue
    print("    %-14s %8d %9.0f %9.0f %9.0f %9.0f"
          % (c, len(a), np.median(a), np.percentile(a, 25), np.percentile(a, 75), a.max()))

line()
print("  crack vs scratch 면적 겹침 — 면적만으로 둘을 가를 수 있는가")
ac = area[cls == "crack"]
asc = area[cls == "scratch"]
if len(ac) and len(asc):
    lo = max(np.percentile(ac, 25), np.percentile(asc, 25))
    hi = min(np.percentile(ac, 75), np.percentile(asc, 75))
    print("    crack   IQR  %8.0f ~ %8.0f" % (np.percentile(ac, 25), np.percentile(ac, 75)))
    print("    scratch IQR  %8.0f ~ %8.0f" % (np.percentile(asc, 25), np.percentile(asc, 75)))
    print("    겹치는 구간:", ("%.0f ~ %.0f" % (lo, hi)) if hi > lo else "없음")

# ---------- 4. 절대 면적 vs 상대 비율 ----------
line("=")
print("4. 절대 픽셀 면적 vs 이미지 대비 비율 — 등급이 얼마나 바뀌는가")
line()
ratio = area / imgarea
print("  이미지 대비 손상 비율: 중앙값 %.3f%%  / 25%% %.3f%%  / 75%% %.3f%%  / 최대 %.1f%%"
      % (np.median(ratio) * 100, np.percentile(ratio, 25) * 100,
         np.percentile(ratio, 75) * 100, ratio.max() * 100))

# 비율 기준 3등분(같은 비중 38.6/32.6/28.8 로 맞춘 경계)
q1, q2 = np.percentile(ratio, [38.6, 38.6 + 32.6])
rel = np.where(ratio < q1, "small", np.where(ratio > q2, "large", "medium"))
print("  비율 기준 경계: small < %.4f%%  /  large > %.4f%%" % (q1 * 100, q2 * 100))
agree = (rel == sml).mean() * 100
print("  두 방식이 같은 등급을 주는 비율: %.1f%%" % agree)
print("  => 다르게 매겨지는 인스턴스: %.1f%% (%d건)" % (100 - agree, (rel != sml).sum()))

line()
print("  이미지 해상도 편차 (면적 기준이 흔들리는 원인)")
allw = []
for s in data:
    for im in data[s]["images"]:
        allw.append(im["width"] * im["height"])
allw = np.array(allw, dtype=float)
print("    이미지 넓이: 중앙값 %.0f · 최소 %.0f · 최대 %.0f · 최대/최소 %.1f배"
      % (np.median(allw), allw.min(), allw.max(), allw.max() / allw.min()))

# ---------- 5. 이미지당 인스턴스 ----------
line("=")
print("5. 이미지당 인스턴스 수 = 청구 부품 수")
line()
per = {}
for s in data:
    for a in data[s]["annotations"]:
        per[(s, a["image_id"])] = per.get((s, a["image_id"]), 0) + 1
cnt = np.array(list(per.values()))
print("  라벨이 있는 이미지 %d장 · 평균 %.2f개 · 중앙값 %d · 최대 %d"
      % (len(cnt), cnt.mean(), np.median(cnt), cnt.max()))
for k in range(1, 9):
    n = (cnt == k).sum()
    print("    %2d개  %5d장  %5.1f%%  %s" % (k, n, n / len(cnt) * 100, "#" * int(n / len(cnt) * 60)))
n = (cnt >= 9).sum()
print("    9+개  %5d장  %5.1f%%" % (n, n / len(cnt) * 100))

# 이미지당 서로 다른 클래스 수
percat = {}
for s in data:
    for a in data[s]["annotations"]:
        percat.setdefault((s, a["image_id"]), set()).add(a["category_id"])
nc = np.array([len(v) for v in percat.values()])
print()
print("  이미지당 서로 다른 손상 유형 수 (수리 방식이 섞이는 정도)")
for k in range(1, 6):
    n = (nc == k).sum()
    print("    %d종  %5d장  %5.1f%%" % (k, n, n / len(nc) * 100))

line("=")
print("완료")
