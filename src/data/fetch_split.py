# -*- coding: utf-8 -*-
"""CarDD 공식 배포본에서 이미지 분할을 받아 data/<split>2017/ 에 풀고 체크섬으로 검증한다.

사용
    python src/data/fetch_split.py test          # 374장
    python src/data/fetch_split.py val           # 810장
    python src/data/fetch_split.py train         # 2,816장
    python src/data/fetch_split.py all

공식 분할: train 2,816 · val 810 · test 374 (논문 V-B 와 일치)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import IMAGES  # noqa: E402
import cardd_zip  # noqa: E402

EXPECT = {"train": 2816, "val": 810, "test": 374}
splits = sys.argv[1:] or ["test"]
if splits == ["all"]:
    splits = ["train", "val", "test"]

ents = cardd_zip.central_directory()
print("공식 zip 항목 %d개" % len(ents))
for sp in splits:
    n, bad = cardd_zip.extract_folder(ents, "CarDD_release/CarDD_COCO/%s2017/" % sp, IMAGES[sp])
    have = len([f for f in os.listdir(IMAGES[sp]) if f.lower().endswith(".jpg")])
    print("%-5s 폴더 %d장 (논문 %d) · 실패 %d  -> %s"
          % (sp, have, EXPECT[sp], bad, "일치" if have == EXPECT[sp] and bad == 0 else "확인 필요"))
