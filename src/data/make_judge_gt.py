# -*- coding: utf-8 -*-
"""운행 판정 정답 200장 뽑기 — 절차 docs/analysis/판정정답_200장_절차.txt

AI Hub 160장: 검증 절반 차 중 val3k · val3kB 에 안 쓴 차, 차마다 1장 (seed 2). 손상 종류로 나눠 뽑음 (심한 쪽을 많이).
  사진의 대표 종류 = Separated > Breakage > Crushed > Scratched 순으로 가장 앞의 것.
CarDD 40장: test2017 에서 유리 · 램프 · 타이어 각 10장 (AI Hub 에 없는 '수리 필요' 종류) + 나머지 10장.
출력 data/judge_gt/images/ (j001.jpg ...) · data/judge_gt/key.json (원본 · 묶음, 평가자에게 안 보여 줌) · data/judge_gt/order.json
사용  python -I src/data/make_judge_gt.py "<160. 차량파손 이미지 데이터 폴더>"
      새 100장 (11/19, v3 규칙 확인용): ... --out judge_gt2 --seed 3 --half   (앞 세트 key.json 의 차 · 사진은 뺌)
"""
import collections, json, os, shutil, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, ANN, IMAGES  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
VA = os.path.join(sys.argv[1], "01.데이터", "2.Validation")
FULL = os.path.join(DATA, "aihub_full")
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
OUT = os.path.join(DATA, arg("--out", "judge_gt"))
SEED = int(arg("--seed", 2))
QA = {"Separated": 35, "Breakage": 45, "Crushed": 40, "Scratched": 40}
QC = {"glass shatter": 10, "lamp broken": 10, "tire flat": 10, "기타": 10}
if "--half" in sys.argv:
    QA = {k: (v + 1) // 2 for k, v in QA.items()}; QA["Breakage"] = 22; QA["Separated"] = 18   # 80장
    QC = {k: v // 2 for k, v in QC.items()}                                                     # 20장
PREV = {}
if OUT != os.path.join(DATA, "judge_gt"):
    PREV = json.load(open(os.path.join(DATA, "judge_gt", "key.json"), encoding="utf-8"))
prev_files = {v["file"] for v in PREV.values()}
prev_cars = {os.path.splitext(v["file"])[0].split("_", 1)[1] for v in PREV.values() if v["src"] == "aihub"}


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1]


rng = np.random.default_rng(SEED)
split = json.load(open(os.path.join(FULL, "split.json")))
used = {car(s) for s in split["val3k"]} | {car(s) for s in json.load(open(os.path.join(FULL, "val3kB", "list.json")))}
val = set(split["val_cars"]) - used - prev_cars
zl = zipfile.ZipFile(os.path.join(VA, "2.라벨링데이터", "VL_damage.zip"), metadata_encoding="cp949")
zs = zipfile.ZipFile(os.path.join(VA, "1.원천데이터", "VS_damage.zip"), metadata_encoding="cp949")
ims = {stem(i.filename): i for i in zs.infolist() if not i.is_dir()}
by = collections.defaultdict(list)
for i in zl.infolist():
    s = stem(i.filename)
    if i.filename.endswith(".json") and car(s) in val and s in ims:
        by[car(s)].append(i)
print("새 차 %d대 (검증 절반 %d대 − val3k · val3kB %d대 − 앞 세트 %d대)" % (len(by), len(split["val_cars"]), len(used), len(prev_cars)))
pool = collections.defaultdict(list)
for c in sorted(by):
    i = by[c][rng.integers(len(by[c]))]
    types = {a.get("damage") for a in json.loads(zl.read(i))["annotations"]}
    top = next((t for t in QA if t in types), None)
    if top:
        pool[top].append(i)
print("대표 종류별 후보:", {t: len(v) for t, v in pool.items()})

items = []
for t, n in QA.items():
    for k in sorted(rng.choice(len(pool[t]), n, replace=False)):
        i = pool[t][k]; s = stem(i.filename)
        items.append(dict(src="aihub", file=s + ".jpg", 묶음=t, img=lambda s=s: zs.read(ims[s])))

d = json.load(open(os.path.join(ANN, "instances_test2017.json")))
cn = {c["id"]: c["name"] for c in d["categories"]}
has = collections.defaultdict(set)
for a in d["annotations"]:
    has[a["image_id"]].add(cn[a["category_id"]])
cp = collections.defaultdict(list)
for im in sorted(d["images"], key=lambda m: m["file_name"]):
    top = next((t for t in ("glass shatter", "lamp broken", "tire flat") if t in has[im["id"]]), "기타")
    if im["file_name"] not in prev_files:
        cp[top].append(im["file_name"])
print("CarDD test 후보:", {t: len(v) for t, v in cp.items()})
for t, n in QC.items():
    for k in sorted(rng.choice(len(cp[t]), n, replace=False)):
        f = cp[t][k]
        items.append(dict(src="cardd_test", file=f, 묶음=t, img=lambda f=f: open(os.path.join(IMAGES["test"], f), "rb").read()))

if os.path.exists(OUT):
    shutil.rmtree(OUT)
os.makedirs(os.path.join(OUT, "images"))
order = rng.permutation(len(items))
key = {}
for n, k in enumerate(order, 1):
    it = items[k]; jid = "j%03d" % n
    open(os.path.join(OUT, "images", jid + ".jpg"), "wb").write(it["img"]())
    key[jid] = dict(src=it["src"], file=it["file"], 묶음=it["묶음"])
json.dump(key, open(os.path.join(OUT, "key.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(sorted(key), open(os.path.join(OUT, "order.json"), "w"))
print("저장:", OUT, len(key), "장", collections.Counter(v["묶음"] for v in key.values()))
