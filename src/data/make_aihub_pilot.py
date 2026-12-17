# -*- coding: utf-8 -*-
"""AI Hub 샘플 1,200장 → 파일럿용 YOLO 분할 데이터 (사전등록 docs/analysis/AIHub_추가학습_파일럿_사전등록.txt)

학습 800 / 검사 400 (seed 0, 쏘카 · 정비업체 비율 유지).
라벨  Scratched → 1 scratch · Crushed → 0 dent · Breakage → 2 crack · Separated → 뺌. 다각형 조각마다 한 줄.
출력  data/aihub_pilot/{images,labels}/{train,test}/ · split.json · manifest.json (CRC32)
      data/aihub_pilot.zip  ← 구글 드라이브 내 드라이브/캡디/ 에 올림 (코랩 노트북 CarDD_05 가 읽음)
"""
import json, os, sys, glob, shutil, zipfile, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import *  # noqa: F401,F403,E402

SRC = os.path.join(EXTERNAL, "aihub581_sample")
LBL = os.path.join(SRC, "라벨링데이터", "TL_damage", "damage")
IMG = os.path.join(SRC, "원천데이터", "TS_damage", "damage")
OUT = os.path.join(DATA, "aihub_pilot")
CLS = {"Scratched": 1, "Crushed": 0, "Breakage": 2}
N_TEST = 400

items = []
for f in sorted(glob.glob(os.path.join(LBL, "*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    items.append((d["images"]["file_name"], d["info"]["name"], d))
rng = np.random.default_rng(0)
test = set()
for src in sorted({s for _, s, _ in items}):
    names = [n for n, s, _ in items if s == src]
    k = round(N_TEST * len(names) / len(items))
    test |= set(rng.choice(names, k, replace=False).tolist())
split = {"train": sorted(n for n, _, _ in items if n not in test), "test": sorted(test)}
print({k: len(v) for k, v in split.items()})

if os.path.exists(OUT):
    shutil.rmtree(OUT)
cnt = {"train": {}, "test": {}}
for name, src, d in items:
    sp = "test" if name in test else "train"
    W, H = d["images"]["width"], d["images"]["height"]
    lines = []
    for a in d["annotations"]:
        if a["damage"] not in CLS:
            continue
        for seg in a["segmentation"]:
            for ring in seg:
                p = np.array(ring, float).reshape(-1, 2)
                if len(p) < 3:
                    continue
                p[:, 0] = np.clip(p[:, 0] / W, 0, 1); p[:, 1] = np.clip(p[:, 1] / H, 0, 1)
                lines.append("%d " % CLS[a["damage"]] + " ".join("%.6f %.6f" % tuple(q) for q in p))
                cnt[sp][a["damage"]] = cnt[sp].get(a["damage"], 0) + 1
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(OUT, sub, sp), exist_ok=True)
    shutil.copy2(os.path.join(IMG, name), os.path.join(OUT, "images", sp, name))
    open(os.path.join(OUT, "labels", sp, name.replace(".jpg", ".txt")), "w").write("\n".join(lines))
print("라벨 조각 수", cnt)
json.dump(split, open(os.path.join(OUT, "split.json"), "w"), indent=0)

man = {}
for r, _, fs in os.walk(OUT):
    for fn in fs:
        p = os.path.join(r, fn); arc = os.path.relpath(p, OUT).replace("\\", "/")
        man[arc] = zlib.crc32(open(p, "rb").read()) & 0xFFFFFFFF
json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"))
zp = os.path.join(DATA, "aihub_pilot.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for arc in list(man) + ["manifest.json"]:
        z.write(os.path.join(OUT, arc), arc)
print("저장", zp, "%.0f MB" % (os.path.getsize(zp) / 1e6))
