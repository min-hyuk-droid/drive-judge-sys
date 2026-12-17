# -*- coding: utf-8 -*-
"""Ultralytics 가 요구하는 폴더 구조로 정리한다.

요구 구조
    CarDD_yolo/
      images/train  images/val  images/test
      labels/train  labels/val  labels/test
      dataset.yaml

라벨은 이미 변환해 두었다(convert.py). 여기서는 배치만 바꾼다.
이미지는 있는 것만 넣고, 없으면 자리만 만든다.
"""
import os, sys, shutil, glob, json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import IMAGES, YOLO_ROOT, YOLO_LABELS  # noqa: E402

ROOT = YOLO_ROOT
ORDER = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
EXP = {"train": 2816, "val": 810, "test": 374}

for sub in ["images", "labels"]:
    for sp in EXP:
        os.makedirs(os.path.join(ROOT, sub, sp), exist_ok=True)

# 라벨은 convert.py 가 data/CarDD_yolo/labels/ 에 바로 쓴다. 여기서는 개수만 센다.
n_lbl = {sp: len(glob.glob(os.path.join(YOLO_LABELS, sp, "*.txt"))) for sp in EXP}

# 이미지: data/<split>2017 -> data/CarDD_yolo/images/<split>  (이미 같은 파일이 있으면 건너뜀)
n_img = {}
for sp in EXP:
    src, dst = IMAGES[sp], os.path.join(ROOT, "images", sp)
    if os.path.isdir(src):
        for f in glob.glob(os.path.join(src, "*.jpg")):
            t = os.path.join(dst, os.path.basename(f))
            if not (os.path.exists(t) and os.path.getsize(t) == os.path.getsize(f)):
                shutil.copy2(f, t)
    n_img[sp] = len(glob.glob(os.path.join(dst, "*.jpg")))

yml = os.path.join(ROOT, "dataset.yaml")
with open(yml, "w", encoding="utf-8") as f:
    f.write("# CarDD — 논문 공식 분할 유지 (2816 / 810 / 374)\n")
    f.write("path: %s\n" % ROOT.replace("\\", "/"))
    f.write("train: images/train\nval: images/val\ntest: images/test\n\n")
    f.write("names:\n")
    for i, n in enumerate(ORDER):
        f.write("  %d: %s\n" % (i, n))

print("=" * 60)
print("%-8s %10s %10s %10s" % ("분할", "라벨", "이미지", "논문"))
print("-" * 60)
ok = True
for sp in EXP:
    good = n_lbl[sp] == n_img[sp] == EXP[sp]
    ok &= good
    print("%-8s %10d %10d %10d  %s" % (sp, n_lbl[sp], n_img[sp], EXP[sp], "일치" if good else "확인 필요"))
print("-" * 60)
print("dataset.yaml:", yml)
if not ok:
    print("-> 이미지가 모자라면: python src/data/fetch_split.py <split>")
    print("-> 라벨이 모자라면:   python src/data/convert.py")
