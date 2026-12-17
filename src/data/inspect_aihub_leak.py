# -*- coding: utf-8 -*-
"""AI Hub 전체 데이터 확인 2 — 학습 · 검증이 정말 나뉘어 있는가, 샘플이 전체를 대표하는가, 파손을 부품으로 나눌 수 있는가.

겹침   같은 사진 = zip 안의 CRC + 크기가 같음 (압축을 풀지 않고 비교) / 같은 차 = 파일 이름의 차량 번호 (as-..., sc-...)
샘플   파일 이름이 같은 전체 데이터 사진과 CRC · 크기 비교, 사진 크기 · 출처 · 손상 크기 분포 비교
부품   VL_damage_part 에서 파손 다각형이 어느 부품 다각형과 가장 많이 겹치는지
사용   python src/data/inspect_aihub_leak.py <'160. 차량파손 이미지 데이터' 폴더>
출력   results/aihub581_full_leak.json · 화면 요약
"""
import collections as C
import json, os, sys, zipfile
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import EXTERNAL, RESULTS  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(sys.argv[1], "01.데이터")
TR, VA = os.path.join(ROOT, "1.Training"), os.path.join(ROOT, "2.Validation")
IMG = {"TS_damage": TR, "VS_damage": VA, "TS_damage_part": TR, "VS_damage_part": VA}
SAMPLE = os.path.join(EXTERNAL, "aihub581_sample")


def infos(name):
    with zipfile.ZipFile(os.path.join(IMG[name], "1.원천데이터", name + ".zip"), metadata_encoding="cp949") as z:
        return [i for i in z.infolist() if not i.is_dir()]


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def car(s):
    return s.split("_", 1)[1] if "_" in s else s


res = {}
files = {n: infos(n) for n in IMG}
crc = {n: {(i.CRC, i.file_size): stem(i.filename) for i in f} for n, f in files.items()}
cars = {n: {car(stem(i.filename)) for i in f} for n, f in files.items()}

print("== 사진 · 차 수")
for n in IMG:
    print("  %-15s 사진 %d · 같은 내용 사진 제외 %d · 차 %d" % (n, len(files[n]), len(crc[n]), len(cars[n])))
    res[n] = dict(사진=len(files[n]), 내용기준=len(crc[n]), 차=len(cars[n]))

print("\n== 세트 사이 겹침 (같은 내용 사진 / 같은 차)")
names = list(IMG)
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        x, y = names[a], names[b]
        same = len(set(crc[x]) & set(crc[y])); cs = len(cars[x] & cars[y])
        print("  %-15s ∩ %-15s 같은 사진 %6d · 같은 차 %6d (앞 세트의 %.1f%% · 뒤 세트의 %.1f%%)"
              % (x, y, same, cs, 100 * cs / len(cars[x]), 100 * cs / len(cars[y])))
        res["%s|%s" % (x, y)] = dict(같은사진=same, 같은차=cs)

# 샘플이 전체를 대표하는가
print("\n== 샘플 1,200장 vs 전체")
ts = {stem(i.filename): i for i in files["TS_damage"]}
sdir = os.path.join(SAMPLE, "원천데이터", "TS_damage", "damage")
same = diff = none = 0; ratio = []
for f in os.listdir(sdir):
    i = ts.get(stem(f)); sz = os.path.getsize(os.path.join(sdir, f))
    if i is None:
        none += 1
    elif i.file_size == sz:
        same += 1
    else:
        diff += 1; ratio.append(sz / i.file_size)
print("  같은 이름 사진: 파일 크기 같음 %d · 다름 %d (샘플/전체 크기 중앙값 %.2f) · 없음 %d"
      % (same, diff, float(np.median(ratio)) if ratio else 0, none))
res["샘플파일"] = dict(같음=same, 다름=diff, 없음=none)


def label_stats(zpath, sub=None):
    s = dict(n=0, src=C.Counter(), size=C.Counter(), share=C.Counter(), frac=C.defaultdict(list))
    with zipfile.ZipFile(zpath, metadata_encoding="cp949") as z:
        L = [i for i in z.infolist() if i.filename.endswith(".json")]
        for i in L:
            d = json.loads(z.read(i).decode("utf-8-sig")); s["n"] += 1
            im = d["images"]; W, H = im["width"], im["height"]
            s["src"][d["info"]["name"]] += 1; s["size"][(W, H)] += 1
            for a in d["annotations"]:
                s["share"][a["damage"]] += 1
                s["frac"][a["damage"]].append(100 * a["area"] / (W * H))
    return s


def sample_stats():
    s = dict(n=0, src=C.Counter(), size=C.Counter(), share=C.Counter(), frac=C.defaultdict(list))
    d0 = os.path.join(SAMPLE, "라벨링데이터", "TL_damage", "damage")
    for f in os.listdir(d0):
        d = json.load(open(os.path.join(d0, f), encoding="utf-8")); s["n"] += 1
        im = d["images"]; W, H = im["width"], im["height"]
        s["src"][d["info"]["name"]] += 1; s["size"][(W, H)] += 1
        for a in d["annotations"]:
            s["share"][a["damage"]] += 1
            s["frac"][a["damage"]].append(100 * a["area"] / (W * H))
    return s


def show(name, s):
    tot = sum(s["share"].values())
    print("  %-10s 사진 %d · 쏘카 %.0f%% · 800×600 %.0f%% · 유형 비중 %s" % (
        name, s["n"], 100 * s["src"]["socar"] / s["n"], 100 * s["size"][(800, 600)] / s["n"],
        {k: round(100 * v / tot) for k, v in s["share"].items()}))
    print("             손상 면적(사진 대비 %%) 중앙값 %s" % {k: round(float(np.median(v)), 2) for k, v in s["frac"].items()})


ss, vs = sample_stats(), label_stats(os.path.join(VA, "2.라벨링데이터", "VL_damage.zip"))
show("샘플", ss); show("VL_damage", vs)

# 파손 x 부품 (VL_damage_part)
print("\n== 파손 다각형이 놓인 부품 (VL_damage_part)")
tab = C.defaultdict(C.Counter); level = C.Counter(); part_names = C.Counter()
with zipfile.ZipFile(os.path.join(VA, "2.라벨링데이터", "VL_damage_part.zip"), metadata_encoding="cp949") as z:
    for i in z.infolist():
        if not i.filename.endswith(".json"):
            continue
        d = json.loads(z.read(i).decode("utf-8-sig"))
        H, W = d["images"]["height"], d["images"]["width"]
        parts = [a for a in d["annotations"] if a.get("part")]
        for p in parts:
            part_names[p["part"]] += 1; level[(p.get("level"))] += 1
        pm = []
        for p in parts:
            m = np.zeros((H, W), np.uint8)
            for seg in p["segmentation"]:
                for ring in seg:
                    if len(ring) >= 3:
                        cv2.fillPoly(m, [np.array(ring, np.int32).reshape(-1, 2)], 1)
            pm.append((p["part"], m))
        for a in d["annotations"]:
            if not a.get("damage"):
                continue
            m = np.zeros((H, W), np.uint8)
            for seg in a["segmentation"]:
                for ring in seg:
                    if len(ring) >= 3:
                        cv2.fillPoly(m, [np.array(ring, np.int32).reshape(-1, 2)], 1)
            best, ov = "없음", 0
            for n, pmk in pm:
                o = int((m & pmk).sum())
                if o > ov:
                    best, ov = n, o
            tab[a["damage"]][best] += 1
print("  부품 이름 전체:", part_names.most_common())
print("  심각도 값:", level.most_common())
for k, v in tab.items():
    print("  %-10s %d개 → %s" % (k, sum(v.values()), v.most_common(14)))
res["파손부품"] = {k: v.most_common() for k, v in tab.items()}
res["부품이름"] = part_names.most_common()
json.dump(res, open(os.path.join(RESULTS, "aihub581_full_leak.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
