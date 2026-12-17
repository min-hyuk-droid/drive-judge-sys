# -*- coding: utf-8 -*-
"""AI Hub 전체 데이터 분할 고정 + 검증 표본 추출 (본 학습 사전등록 1절, 11/5 수정 반영)

검증 / 검사 = VS_damage 의 차를 절반씩 (사진이 아니라 차 단위. 같은 차 사진이 양쪽에 들어가지 않게, seed 0, 쏘카 · 정비업체 따로)
학습 제외  = 샘플 1,200장 · VS_damage 와 같은 차 · 라벨만 있고 사진이 없는 것
검증 표본  = 검증 절반에서 차 3,000대, 차마다 사진 1장 → data/aihub_full/val3k/{images,labels}
출력       = data/aihub_full/split.json. 검사 절반의 사진은 여기서 꺼내지 않는다.
사용  python src/data/make_aihub_split.py <'160. 차량파손 이미지 데이터' 폴더>
"""
import json, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, EXTERNAL  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(sys.argv[1], "01.데이터")
VA, TR = os.path.join(ROOT, "2.Validation"), os.path.join(ROOT, "1.Training")
OUT = os.path.join(DATA, "aihub_full")
N_VAL = 3000


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1]


zl = zipfile.ZipFile(os.path.join(VA, "2.라벨링데이터", "VL_damage.zip"), metadata_encoding="cp949")
zs = zipfile.ZipFile(os.path.join(VA, "1.원천데이터", "VS_damage.zip"), metadata_encoding="cp949")
labs = {stem(i.filename): i for i in zl.infolist() if i.filename.endswith(".json")}
ims = {stem(i.filename): i for i in zs.infolist() if not i.is_dir()}

by_src = {"as": {}, "sc": {}}
for s in sorted(labs):
    by_src[car(s).split("-")[0]].setdefault(car(s), []).append(s)

rng = np.random.default_rng(0)
val, test = [], []
for src in sorted(by_src):
    cs = sorted(by_src[src]); rng.shuffle(cs); h = len(cs) // 2
    val += cs[:h]; test += cs[h:]
print("차: 검증 %d · 검사 %d (겹침 %d)" % (len(val), len(test), len(set(val) & set(test))))

all_cars = {c: v for d in by_src.values() for c, v in d.items()}
vs_cars = set(all_cars)
with zipfile.ZipFile(os.path.join(TR, "1.원천데이터", "TS_damage.zip"), metadata_encoding="cp949") as z:
    ts = {stem(i.filename) for i in z.infolist() if not i.is_dir()}
sample = {stem(f) for f in os.listdir(os.path.join(EXTERNAL, "aihub581_sample", "라벨링데이터", "TL_damage", "damage"))}
ex_car = sorted(s for s in ts if car(s) in vs_cars)
print("학습 제외: 샘플 %d · 검증 쪽과 같은 차 %d장 → 쓸 수 있는 TS_damage %d장" % (len(sample & ts), len(ex_car), len(ts - sample - set(ex_car))))

pick_cars = rng.choice(sorted(val), N_VAL, replace=False).tolist()
val3k = sorted(str(rng.choice(sorted(all_cars[c]))) for c in pick_cars)

os.makedirs(os.path.join(OUT, "val3k", "images"), exist_ok=True)
os.makedirs(os.path.join(OUT, "val3k", "labels"), exist_ok=True)
for s in val3k:
    open(os.path.join(OUT, "val3k", "images", s + ".jpg"), "wb").write(zs.read(ims[s]))
    open(os.path.join(OUT, "val3k", "labels", s + ".json"), "wb").write(zl.read(labs[s]))
json.dump(dict(val_cars=sorted(val), test_cars=sorted(test), train_exclude_same_car=ex_car, train_exclude_sample=sorted(sample & ts), val3k=val3k),
          open(os.path.join(OUT, "split.json"), "w"), indent=0)
print("저장", os.path.join(OUT, "split.json"), "· 검증 표본", len(val3k))
