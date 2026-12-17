# -*- coding: utf-8 -*-
"""부위(부품) 분할 학습 데이터 — 사전등록 docs/analysis/부위모델_사전등록.txt

원천  TL/VL_damage_part 라벨(부품 다각형) + TS/VS_damage_part 사진
제외  검출기 검증 · 검사에 쓴 VS_damage 차 전부(split.json val_cars · test_cars) → 나중에 판정 모듈을 그 사진으로 재도 누수 없음
분할  남은 차를 seed 0 으로 섞어 검사 5% · 검증 3% · 학습 나머지 (차 단위). 차마다 사진 1장 (같은 사진이 두 세트에 있으면 하나만)
      학습은 최대 N장 (기본 전부)
클래스 좌우를 합친 부위 (PART_MAP). 지도에 없는 부품(희귀)은 라벨에서 뺌
출력  data/aihub_part/{images,labels}/{train,val,test} · json/{val,test}(원본 라벨: 손상 다각형 포함, 손상→부위 평가용)
      lists.json · manifest.json(CRC) · data/aihub_part.zip (구글 드라이브 내 드라이브/캡디/ 에 올림, 노트북 CarDD_11)
사용  python -I src/data/make_aihub_part.py "<160. 차량파손 이미지 데이터 폴더>" [N]
"""
import json, os, shutil, sys, zipfile, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(sys.argv[1], "01.데이터")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6   # 기본: 학습 차 전부 (차마다 1장)
OUT = os.path.join(DATA, "aihub_part")
SETS = {"TS": (os.path.join(ROOT, "1.Training", "2.라벨링데이터", "TL_damage_part.zip"), os.path.join(ROOT, "1.Training", "1.원천데이터", "TS_damage_part.zip")),
        "VS": (os.path.join(ROOT, "2.Validation", "2.라벨링데이터", "VL_damage_part.zip"), os.path.join(ROOT, "2.Validation", "1.원천데이터", "VS_damage_part.zip"))}
# 좌우 합침. 값 = 학습 클래스 이름 (사전등록 2절 표와 같아야 함)
PART_MAP = {"Front bumper": "front_bumper", "Rear bumper": "rear_bumper", "Bumper": None,
            "Front fender": "front_fender", "Rear fender": "rear_fender",
            "Front door": "front_door", "Rear door": "rear_door",
            "Bonnet": "bonnet", "Trunk lid": "trunk_lid",
            "Head lights": "head_lamp", "Rear lamp": "rear_lamp", "Side mirror": "side_mirror",
            "Front Wheel": "front_wheel", "Rear Wheel": "rear_wheel", "Rocker panel": "rocker_panel",
            "A pillar": None, "C pillar": None, "Roof": None, "Windshield": None, "Rear windshield": None, "Undercarriage": None}
# 유리 · 필러 · 지붕 · 하부는 다각형이 학습 세트 전체에 60~430개뿐이라 뺌 (사전등록 2절)
NAMES = sorted({v for v in PART_MAP.values() if v})


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1] if "_" in s else s


def base_part(p):
    return p.split("(")[0].strip()


def polys(a):
    out = []
    for seg in a.get("segmentation") or []:
        for r in (seg if seg and isinstance(seg[0], list) else [seg]):
            p = np.array(r, np.float64).reshape(-1, 2)
            if len(p) >= 3:
                out.append(p)
    return out


split = json.load(open(os.path.join(DATA, "aihub_full", "split.json"), encoding="utf-8"))
banned = set(split["val_cars"]) | set(split["test_cars"])

lab_zip, img_zip, labs, imgs = {}, {}, {}, {}
for k, (lz, iz) in SETS.items():
    lab_zip[k] = zipfile.ZipFile(lz, metadata_encoding="cp949"); img_zip[k] = zipfile.ZipFile(iz, metadata_encoding="cp949")
    labs[k] = {stem(i.filename): i for i in lab_zip[k].infolist() if i.filename.endswith(".json")}
    imgs[k] = {stem(i.filename): i for i in img_zip[k].infolist() if not i.is_dir()}
pool = {}   # stem → 세트 (TS 우선, 같은 사진이 VS 에도 있으면 하나만)
for k in ("TS", "VS"):
    for s in labs[k]:
        if s in imgs[k] and s not in pool:
            pool[s] = k
by_car = {}
for s, k in pool.items():
    if car(s) not in banned:
        by_car.setdefault(car(s), []).append(s)
print("사진 %d · 차 %d (VS_damage 차 %d대와 겹치는 사진 제외)" % (len(pool), len(by_car), len(banned)), flush=True)

rng = np.random.default_rng(0)
cars = sorted(by_car); rng.shuffle(cars)
n_te, n_va = int(len(cars) * 0.05), int(len(cars) * 0.03)
parts = {"test": cars[:n_te], "val": cars[n_te:n_te + n_va], "train": cars[n_te + n_va:]}
pick = {sp: sorted(str(rng.choice(sorted(by_car[c]))) for c in cs) for sp, cs in parts.items()}
if len(pick["train"]) > N:
    pick["train"] = sorted(rng.choice(pick["train"], N, replace=False).tolist())
print({sp: len(v) for sp, v in pick.items()}, flush=True)

if os.path.exists(OUT):
    shutil.rmtree(OUT)
man, stat = {}, {sp: {n: 0 for n in NAMES} for sp in pick}
for sp, ss in pick.items():
    for d in ("images", "labels"):
        os.makedirs(os.path.join(OUT, d, sp), exist_ok=True)
    if sp != "train":
        os.makedirs(os.path.join(OUT, "json", sp), exist_ok=True)
    for j, s in enumerate(ss):
        k = pool[s]
        raw = lab_zip[k].read(labs[k][s]); d = json.loads(raw.decode("utf-8"))
        W, H = d["images"]["width"], d["images"]["height"]
        lines = []
        for a in d["annotations"]:
            name = PART_MAP.get(base_part(a["part"])) if a.get("part") else None
            if not name:
                continue
            for p in polys(a):
                xy = np.clip(p / [W, H], 0, 1)
                lines.append("%d " % NAMES.index(name) + " ".join("%.5f %.5f" % (float(u), float(v)) for u, v in xy))
            stat[sp][name] += 1
        ext = os.path.splitext(imgs[k][s].filename)[1].lower() or ".jpg"
        rel_i = "images/%s/%s%s" % (sp, s, ext); rel_l = "labels/%s/%s.txt" % (sp, s)
        data_i = img_zip[k].read(imgs[k][s])
        open(os.path.join(OUT, rel_i), "wb").write(data_i)
        open(os.path.join(OUT, rel_l), "w").write("\n".join(lines))
        man[rel_i] = zlib.crc32(data_i) & 0xFFFFFFFF
        man[rel_l] = zlib.crc32("\n".join(lines).encode()) & 0xFFFFFFFF
        if sp != "train":
            rel_j = "json/%s/%s.json" % (sp, s); open(os.path.join(OUT, rel_j), "wb").write(raw)
            man[rel_j] = zlib.crc32(raw) & 0xFFFFFFFF
        if j % 5000 == 0:
            print("  %s %d/%d" % (sp, j, len(ss)), flush=True)
json.dump({"names": NAMES, "part_map": PART_MAP, "pick": pick, "stat": stat, "seed": 0}, open(os.path.join(OUT, "lists.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8").write(
    "path: /content/aihub_part\ntrain: images/train\nval: images/val\n\nnames:\n" + "".join("  %d: %s\n" % (i, n) for i, n in enumerate(NAMES)))
print("부위 다각형 수:", json.dumps(stat, ensure_ascii=False), flush=True)
zp = os.path.join(DATA, "aihub_part.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for rel in list(man) + ["lists.json", "manifest.json", "data.yaml"]:
        z.write(os.path.join(OUT, rel), rel)
print("저장:", zp, "%.2f GB" % (os.path.getsize(zp) / 1e9))
