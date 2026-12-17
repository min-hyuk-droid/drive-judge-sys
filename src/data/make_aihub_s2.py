# -*- coding: utf-8 -*-
"""본 학습 S2 · S3 · S4 학습 데이터 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt

make_aihub_s1.py 와 같은 뽑기(seed 0, 차마다 1장)에서 유형 균형 N장 (기본 20,000 = S2, 60,000 = S3, 157,547 = S4 전체): 찌그러짐 있는 사진 1/3 · 파손 있는 사진 1/3 · 나머지는 대표 순서.
라벨  Scratched → 1 scratch · Crushed → 0 dent · Breakage → 2 crack · Separated → 뺌.
출력  data/aihub_s{2,3,4}/{images,labels}/train/ · lists.json · manifest.json
      data/aihub_s{2,3,4}.zip  ← 구글 드라이브 내 드라이브/캡디/ 에 올림 (노트북 CarDD_07 · CarDD_08 · CarDD_09)
사용  python src/data/make_aihub_s2.py <'160. 차량파손 이미지 데이터' 폴더> [60000|157547]
"""
import collections as C
import json, os, shutil, sys, zipfile, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
TR = os.path.join(sys.argv[1], "01.데이터", "1.Training")
FULL = os.path.join(DATA, "aihub_full")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
NAME = "aihub_s4" if N > 60000 else "aihub_s3" if N > 20000 else "aihub_s2"
OUT = os.path.join(DATA, NAME)
CLS = {"Scratched": 1, "Crushed": 0, "Breakage": 2}


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1]


split = json.load(open(os.path.join(FULL, "split.json")))
exclude = set(split["train_exclude_same_car"]) | set(split["train_exclude_sample"])
idx = json.load(open(os.path.join(FULL, "ts_index.json")))
S1 = json.load(open(os.path.join(DATA, "aihub_s1", "lists.json")))
s1_bal = S1["bal"]
zs = zipfile.ZipFile(os.path.join(TR, "1.원천데이터", "TS_damage.zip"), metadata_encoding="cp949")
zl = zipfile.ZipFile(os.path.join(TR, "2.라벨링데이터", "TL_damage.zip"), metadata_encoding="cp949")
ims = {stem(i.filename): i for i in zs.infolist() if not i.is_dir()}
labs = {stem(i.filename): i for i in zl.infolist() if i.filename.endswith(".json")}

# make_aihub_s1.py 와 같은 순서
rng = np.random.default_rng(0)
stems = sorted(s for s in idx if s not in exclude)
rng.shuffle(stems)
seen, one = set(), []
for s in stems:
    if car(s) not in seen:
        seen.add(car(s)); one.append(s)

# 대표 순서: make_aihub_s1.py 와 같은 규칙. 앞 20,000장은 S1 의 rep_s2 와 같음
by = {k: [s for s in one if idx[s][0] == k] for k in ("socar", "external")}
share = len(by["socar"]) / len(one)
rep, a, b = [], 0, 0
while len(rep) < N:
    if b >= len(by["external"]) or (a < len(by["socar"]) and a < share * (len(rep) + 1)):
        rep.append(by["socar"][a]); a += 1
    else:
        rep.append(by["external"][b]); b += 1
assert rep[:20000] == S1["rep_s2"]

n_each = N // 3
crushed = [s for s in one if "Crushed" in idx[s][1]][:n_each]
broken = [s for s in one if "Breakage" in idx[s][1] and s not in set(crushed)][:n_each]
taken = set(crushed) | set(broken)
bal = crushed + broken + [s for s in rep if s not in taken][:N - len(taken)]
assert len(bal) == N == len(set(bal)) == len({car(s) for s in bal})
bad = {car(s) for s in bal} & (set(split["val_cars"]) | set(split["test_cars"]))
assert not bad and not set(bal) & set(split["train_exclude_sample"])
c = C.Counter(k for s in bal for k in idx[s][1])
print("균형 %d  유형이 있는 사진 %%: %s, 쏘카 %.1f%%" % (N, {k: round(100 * v / N, 1) for k, v in c.most_common()}, 100 * sum(idx[s][0] == "socar" for s in bal) / N))
print("S1 균형 5,000 중 포함 %d · 검증 · 검사 차와 겹침 0 · 샘플과 겹침 0" % len(set(s1_bal) & set(bal)))

if os.path.exists(OUT):
    shutil.rmtree(OUT)
for sub in ("images", "labels"):
    os.makedirs(os.path.join(OUT, sub, "train"))
inst = C.Counter()
for s in sorted(bal):
    d = json.loads(zl.read(labs[s]).decode("utf-8-sig"))
    W, H = d["images"]["width"], d["images"]["height"]
    lines = []
    for a2 in d["annotations"]:
        if a2["damage"] not in CLS:
            continue
        for seg in a2["segmentation"]:
            for ring in seg:
                p = np.array(ring, float).reshape(-1, 2)
                if len(p) < 3:
                    continue
                p[:, 0] = np.clip(p[:, 0] / W, 0, 1); p[:, 1] = np.clip(p[:, 1] / H, 0, 1)
                lines.append("%d " % CLS[a2["damage"]] + " ".join("%.6f %.6f" % tuple(q) for q in p))
                inst[a2["damage"]] += 1
    open(os.path.join(OUT, "images", "train", s + ".jpg"), "wb").write(zs.read(ims[s]))
    open(os.path.join(OUT, "labels", "train", s + ".txt"), "w").write("\n".join(lines))
print("라벨 조각", dict(inst))
json.dump(dict(bal=bal), open(os.path.join(OUT, "lists.json"), "w"), indent=0)

man = {}
for r, _, fs in os.walk(OUT):
    for fn in fs:
        p = os.path.join(r, fn); arc = os.path.relpath(p, OUT).replace("\\", "/")
        man[arc] = zlib.crc32(open(p, "rb").read()) & 0xFFFFFFFF
json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
zp = os.path.join(DATA, NAME + ".zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for arc in list(man) + ["manifest.json"]:
        z.write(os.path.join(OUT, arc), arc)
print("저장", zp, "%.0f MB" % (os.path.getsize(zp) / 1e6))
