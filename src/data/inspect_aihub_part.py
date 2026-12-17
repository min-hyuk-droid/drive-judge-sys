# -*- coding: utf-8 -*-
"""AI Hub 부품 라벨 세트(TL/VL_damage_part) 확인 — 부위 모델 사전등록 0절 (학습 전, 사진은 안 엶)

1) 부품 종류 · 개수 (사진 수, 다각형 수)
2) 차 겹침: TS_part · VS_part · VS_damage(검출기 검증/검사 절반 split.json) 사이 같은 차
3) 손상 → 부위: 손상 다각형마다 가장 많이 겹치는 부품 다각형 (1/4 크기로 그려서 계산)
4) 실제 수리 기록(repair): 부위 × 손상 종류별 조치(교환 exchange · 판금 sheet_metal · 수리 repair · 도장 coating) 분포
   특히 범퍼 깨짐(Breakage)이 교환 / 수리 / 도장만 중 무엇이었는지 (범퍼 판정 기준 근거용)
출력 results/aihub_part_inspect.json
사용 python -I src/data/inspect_aihub_part.py "<160. 차량파손 이미지 데이터 폴더>"
"""
import json, os, sys, zipfile, collections
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, RESULTS  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(sys.argv[1], "01.데이터")
ZIPS = {"TS_part": os.path.join(ROOT, "1.Training", "2.라벨링데이터", "TL_damage_part.zip"),
        "VS_part": os.path.join(ROOT, "2.Validation", "2.라벨링데이터", "VL_damage_part.zip")}
SC = 4   # 겹침 계산용 축소 배율


def car(stem):
    return stem.split("_", 1)[1] if "_" in stem else stem


def polys(a):
    out = []
    for seg in a.get("segmentation") or []:
        for r in (seg if seg and isinstance(seg[0], list) else [seg]):
            p = np.array(r, np.float32).reshape(-1, 2)
            if len(p) >= 3:
                out.append(p)
    return out


def raster(ps, hw):
    m = np.zeros(hw, np.uint8)
    for p in ps:
        cv2.fillPoly(m, [np.round(p / SC).astype(np.int32)], 1)
    return m


def base_part(p):
    """좌우 합침: 'Front fender(R)' → 'Front fender'."""
    return p.split("(")[0].strip() if p else p


def repairs(r):
    if not r:
        return []
    if isinstance(r, str):
        r = [r]
    out = []
    for s in r:
        if ":" in s:
            p, acts = s.split(":", 1)
            out.append((p.strip(), frozenset(a.strip() for a in acts.split(",") if a.strip())))
    return out


split = json.load(open(os.path.join(DATA, "aihub_full", "split.json"), encoding="utf-8"))
vs_damage_cars = set(split.get("val_cars", [])) | set(split.get("test_cars", []))
print("split.json 키:", list(split)[:10], "· VS_damage 차", len(vs_damage_cars), flush=True)

R = {"부품_다각형": {}, "부품_사진": {}, "사진수": {}, "차": {}}
cars = {}
dmg2part = collections.Counter()           # (손상, 부위) 다각형 수
act = collections.defaultdict(collections.Counter)   # (부위, 손상) → 조치 조합
for name, zp in ZIPS.items():
    z = zipfile.ZipFile(zp, metadata_encoding="cp949")
    js = [i for i in z.infolist() if i.filename.endswith(".json")]
    pc, pim = collections.Counter(), collections.Counter()
    cars[name] = set()
    for k, info in enumerate(js):
        d = json.loads(z.read(info).decode("utf-8"))
        stem = os.path.splitext(os.path.basename(info.filename))[0]
        cars[name].add(car(stem))
        H, W = d["images"]["height"], d["images"]["width"]; hw = (H // SC + 1, W // SC + 1)
        parts = [(base_part(a["part"]), polys(a)) for a in d["annotations"] if a.get("part")]
        dmgs = [(a["damage"], polys(a)) for a in d["annotations"] if a.get("damage")]
        for p in {p for p, _ in parts}:
            pim[p] += 1
        for p, _ in parts:
            pc[p] += 1
        pm = [(p, raster(ps, hw)) for p, ps in parts]
        rep = repairs(next((a.get("repair") for a in d["annotations"] if a.get("repair")), None))
        for dt, ps in dmgs:
            m = raster(ps, hw); s = m.sum()
            best = max(pm, key=lambda t: (t[1] & m).sum(), default=None) if s else None
            bp = best[0] if best is not None and (best[1] & m).sum() > 0 else "없음"
            dmg2part[(dt, bp)] += 1
            for rp, acts in rep:
                if bp != "없음" and (base_part(rp) == bp or (rp == "Bumper" and "bumper" in bp.lower())):
                    act[(bp, dt)]["+".join(sorted(acts))] += 1
        if k % 5000 == 0:
            print("  %s %d/%d" % (name, k, len(js)), flush=True)
    R["부품_다각형"][name] = pc.most_common(); R["부품_사진"][name] = pim.most_common(); R["사진수"][name] = len(js)
R["차"] = {"TS_part": len(cars["TS_part"]), "VS_part": len(cars["VS_part"]),
          "TS_part∩VS_part": len(cars["TS_part"] & cars["VS_part"]),
          "TS_part∩VS_damage": len(cars["TS_part"] & vs_damage_cars), "VS_part∩VS_damage": len(cars["VS_part"] & vs_damage_cars)}
R["손상→부위"] = {f"{d}|{p}": n for (d, p), n in dmg2part.most_common()}
R["조치"] = {f"{p}|{d}": c.most_common(12) for (p, d), c in sorted(act.items(), key=lambda t: -sum(t[1].values()))}
json.dump(R, open(os.path.join(RESULTS, "aihub_part_inspect.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("사진수", "차")}, ensure_ascii=False))
print("부품(TS):", R["부품_사진"]["TS_part"][:30])
for key in ("Front bumper|Breakage", "Rear bumper|Breakage", "Front bumper|Crushed", "Front bumper|Scratched", "Front bumper|Separated", "Rear bumper|Separated"):
    print(key, R["조치"].get(key, [])[:8])
