# -*- coding: utf-8 -*-
"""검사 절반 표본 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt '최종 검출기 확정 · 검사 절반 측정 계획'

split.json 의 test_cars 전체, 차마다 사진 1장 (seed 2) → data/aihub_full/test/{images,labels}. 한 번만 씀.
검증 차 · val3k · val3kB · 학습 사진(S4)과 차가 겹치지 않는지 확인.
사용  python -I src/data/make_aihub_test.py <'160. 차량파손 이미지 데이터' 폴더>
"""
import json, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
VA = os.path.join(sys.argv[1], "01.데이터", "2.Validation")
FULL = os.path.join(DATA, "aihub_full")
OUT = os.path.join(FULL, "test")


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1]


split = json.load(open(os.path.join(FULL, "split.json")))
test = set(split["test_cars"])
zl = zipfile.ZipFile(os.path.join(VA, "2.라벨링데이터", "VL_damage.zip"), metadata_encoding="cp949")
zs = zipfile.ZipFile(os.path.join(VA, "1.원천데이터", "VS_damage.zip"), metadata_encoding="cp949")
labs = {stem(i.filename): i for i in zl.infolist() if i.filename.endswith(".json")}
ims = {stem(i.filename): i for i in zs.infolist() if not i.is_dir()}
by = {}
for s in sorted(labs):
    if car(s) in test and s in ims:
        by.setdefault(car(s), []).append(s)
rng = np.random.default_rng(2)
pick = sorted(str(rng.choice(by[c])) for c in sorted(by))

cars = {car(s) for s in pick}
vb = json.load(open(os.path.join(FULL, "val3kB", "list.json")))
s4 = {car(stem(f)) for f in os.listdir(os.path.join(DATA, "aihub_s4", "images", "train")) if "_" in f}
print("겹침: 검증 차 %d · val3k %d · val3kB %d · S4 학습 차 %d" % (
    len(cars & set(split["val_cars"])), len(cars & {car(s) for s in split["val3k"]}), len(cars & {car(s) for s in vb}), len(cars & s4)))
assert not cars & set(split["val_cars"]) and not cars & s4
for sub in ("images", "labels"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
for s in pick:
    open(os.path.join(OUT, "images", s + ".jpg"), "wb").write(zs.read(ims[s]))
    open(os.path.join(OUT, "labels", s + ".json"), "wb").write(zl.read(labs[s]))
json.dump(pick, open(os.path.join(OUT, "list.json"), "w"), indent=0)
print("검사 차 %d → 표본 %d장" % (len(by), len(pick)))
