# -*- coding: utf-8 -*-
"""본 학습 1차(S1) 학습 데이터 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt

대상  TS_damage 중 사진이 있고, 샘플 1,200장 · 검증 쪽과 같은 차가 아닌 것. 차마다 1장 (seed 0).
목록  rep  = 대표 순서 (쏘카 · 정비업체 비율 유지). 앞 5,000장 = S1, 앞 20,000장 = S2 (S1 을 포함)
      bal  = 유형 균형 5,000장 (찌그러짐 있는 사진 1/3 · 파손 있는 사진 1/3 · 나머지는 대표 순서)
라벨  Scratched → 1 scratch · Crushed → 0 dent · Breakage → 2 crack · Separated → 뺌. 다각형 조각마다 한 줄.
출력  data/aihub_s1/{images,labels}/train/ · lists.json · manifest.json
      data/aihub_s1.zip  ← 구글 드라이브 내 드라이브/캡디/ 에 올림 (노트북 CarDD_06)
사용  python src/data/make_aihub_s1.py <'160. 차량파손 이미지 데이터' 폴더>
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
OUT = os.path.join(DATA, "aihub_s1")
CLS = {"Scratched": 1, "Crushed": 0, "Breakage": 2}
N_S1, N_S2 = 5000, 20000


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1]


split = json.load(open(os.path.join(FULL, "split.json")))
exclude = set(split["train_exclude_same_car"]) | set(split["train_exclude_sample"])
zs = zipfile.ZipFile(os.path.join(TR, "1.원천데이터", "TS_damage.zip"), metadata_encoding="cp949")
zl = zipfile.ZipFile(os.path.join(TR, "2.라벨링데이터", "TL_damage.zip"), metadata_encoding="cp949")
ims = {stem(i.filename): i for i in zs.infolist() if not i.is_dir()}
labs = {stem(i.filename): i for i in zl.infolist() if i.filename.endswith(".json")}

idx_path = os.path.join(FULL, "ts_index.json")
if os.path.exists(idx_path):
    idx = json.load(open(idx_path))
else:
    idx = {}
    for s, i in labs.items():
        if s not in ims:
            continue
        d = json.loads(zl.read(i).decode("utf-8-sig"))
        idx[s] = [d["info"]["name"], sorted({a["damage"] for a in d["annotations"]})]
    json.dump(idx, open(idx_path, "w"))
print("라벨 + 사진 짝", len(idx))

rng = np.random.default_rng(0)
stems = sorted(s for s in idx if s not in exclude)
rng.shuffle(stems)
seen, one = set(), []
for s in stems:
    if car(s) not in seen:
        seen.add(car(s)); one.append(s)
print("쓸 수 있는 사진 %d → 차마다 1장 %d" % (len(stems), len(one)))

# 대표 순서: 출처 비율을 유지하며 앞에서부터
by = {k: [s for s in one if idx[s][0] == k] for k in ("socar", "external")}
share = len(by["socar"]) / len(one)
rep, a, b = [], 0, 0
while len(rep) < N_S2:
    if a < share * (len(rep) + 1):
        rep.append(by["socar"][a]); a += 1
    else:
        rep.append(by["external"][b]); b += 1
s1 = rep[:N_S1]

# 유형 균형: 대표 순서와 같은 뽑기에서 찌그러짐 · 파손을 먼저 채움
n_each = N_S1 // 3
crushed = [s for s in one if "Crushed" in idx[s][1]][:n_each]
broken = [s for s in one if "Breakage" in idx[s][1] and s not in set(crushed)][:n_each]
taken = set(crushed) | set(broken)
bal = crushed + broken + [s for s in rep if s not in taken][:N_S1 - len(taken)]


def mix(lst):
    c = C.Counter(k for s in lst for k in idx[s][1])
    return {k: round(100 * v / len(lst), 1) for k, v in c.most_common()}, round(100 * sum(idx[s][0] == "socar" for s in lst) / len(lst), 1)


print("S1 대표 5,000  유형이 있는 사진 %%, 쏘카 %%:", mix(s1))
print("S1 균형 5,000  유형이 있는 사진 %%, 쏘카 %%:", mix(bal))
print("겹침 %d · 합집합 %d" % (len(set(s1) & set(bal)), len(set(s1) | set(bal))))

if os.path.exists(OUT):
    shutil.rmtree(OUT)
for sub in ("images", "labels"):
    os.makedirs(os.path.join(OUT, sub, "train"))
inst = C.Counter()
for s in sorted(set(s1) | set(bal)):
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
json.dump(dict(s1=s1, bal=bal, rep_s2=rep), open(os.path.join(OUT, "lists.json"), "w"), indent=0)

man = {}
for r, _, fs in os.walk(OUT):
    for fn in fs:
        p = os.path.join(r, fn); arc = os.path.relpath(p, OUT).replace("\\", "/")
        man[arc] = zlib.crc32(open(p, "rb").read()) & 0xFFFFFFFF
json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
zp = os.path.join(DATA, "aihub_s1.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for arc in list(man) + ["manifest.json"]:
        z.write(os.path.join(OUT, arc), arc)
print("저장", zp, "%.0f MB" % (os.path.getsize(zp) / 1e6))
