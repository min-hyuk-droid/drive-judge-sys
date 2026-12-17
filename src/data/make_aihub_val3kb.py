# -*- coding: utf-8 -*-
"""S1 재현 확인용 새 검증 표본 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt

검증 절반 중 val3k 에 안 쓴 차에서 3,000대, 차마다 사진 1장 (seed 1) → data/aihub_full/val3kB/{images,labels}. 검사 절반은 안 건드림.
사용  python src/data/make_aihub_val3kb.py <'160. 차량파손 이미지 데이터' 폴더>
"""
import json, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
VA = os.path.join(sys.argv[1], "01.데이터", "2.Validation")
FULL = os.path.join(DATA, "aihub_full")
OUT = os.path.join(FULL, "val3kB")


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1]


split = json.load(open(os.path.join(FULL, "split.json")))
zl = zipfile.ZipFile(os.path.join(VA, "2.라벨링데이터", "VL_damage.zip"), metadata_encoding="cp949")
zs = zipfile.ZipFile(os.path.join(VA, "1.원천데이터", "VS_damage.zip"), metadata_encoding="cp949")
labs = {stem(i.filename): i for i in zl.infolist() if i.filename.endswith(".json")}
ims = {stem(i.filename): i for i in zs.infolist() if not i.is_dir()}
used, val = {car(s) for s in split["val3k"]}, set(split["val_cars"])
by = {}
for s in sorted(labs):
    if car(s) in val and car(s) not in used and s in ims:
        by.setdefault(car(s), []).append(s)
rng = np.random.default_rng(1)
pick = sorted(str(rng.choice(by[c])) for c in rng.choice(sorted(by), 3000, replace=False))
assert not {car(s) for s in pick} & set(split["test_cars"]) and not {car(s) for s in pick} & used
for sub in ("images", "labels"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
for s in pick:
    open(os.path.join(OUT, "images", s + ".jpg"), "wb").write(zs.read(ims[s]))
    open(os.path.join(OUT, "labels", s + ".json"), "wb").write(zl.read(labs[s]))
json.dump(pick, open(os.path.join(OUT, "list.json"), "w"), indent=0)
print("남은 차 %d → 표본 %d장 (검사 절반 · val3k 와 겹침 0)" % (len(by), len(pick)))
