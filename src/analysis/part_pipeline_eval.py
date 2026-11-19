# -*- coding: utf-8 -*-
"""실제 조건(검출기 마스크) 부위 정확도 + 램프 보완 규칙 비교 — 부위모델_사전등록.txt '실제 조건 + 램프 보완 규칙'
입력  data/cache/part_pipeline_<split>.json (part_pipeline_cache.py)
사용  python -I src/analysis/part_pipeline_eval.py [--split val|test]
출력  results/experiments/part_pipeline_<split>.json
"""
import json, os, sys, collections
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, CACHE, RESULTS_EXP  # noqa: E402
from decide import TH_OUT  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SPLIT = "test" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test" else "val"
D = os.path.join(DATA, "aihub_part")
L = json.load(open(os.path.join(D, "lists.json"), encoding="utf-8"))
PART_MAP = L["part_map"]
GROUP = {"front_bumper": "범퍼", "rear_bumper": "범퍼", "front_fender": "패널", "rear_fender": "패널", "front_door": "패널",
         "rear_door": "패널", "bonnet": "패널", "trunk_lid": "패널", "rocker_panel": "패널",
         "head_lamp": "램프", "rear_lamp": "램프", "side_mirror": "미러", "front_wheel": "휠", "rear_wheel": "휠"}
LAMPS = ("head_lamp", "rear_lamp")
SC = 4
cache = json.load(open(os.path.join(CACHE, "part_pipeline_%s.json" % SPLIT)))


def raster(polys, hw):
    m = np.zeros(hw, np.uint8)
    for p in polys:
        p = np.asarray(p, np.float32).reshape(-1, 2)
        if len(p) >= 3:
            cv2.fillPoly(m, [np.round(p / SC).astype(np.int32)], 1)
    return m


def gpolys(a):
    out = []
    for seg in a.get("segmentation") or []:
        for r in (seg if seg and isinstance(seg[0], list) else [seg]):
            out.append(np.array(r, np.float32).reshape(-1, 2))
    return out


# 손상마다: 정답 부위, 검출기 짝 여부, 짝 마스크와 부위 예측들의 겹침 (면적 비) — 규칙은 이걸로 계산
recs = []
for f, c in cache.items():
    s = os.path.splitext(f)[0]
    d = json.load(open(os.path.join(D, "json", SPLIT, s + ".json"), encoding="utf-8"))
    H, W = d["images"]["height"], d["images"]["width"]; hw = (H // SC + 1, W // SC + 1)
    gp = [(PART_MAP.get(a["part"].split("(")[0].strip()), raster(gpolys(a), hw)) for a in d["annotations"] if a.get("part")]
    gp = [(n, m) for n, m in gp if n]
    det = [(cl, cf, raster([pg], hw)) for cl, cf, pg in c["det"] if cf >= TH_OUT.get(cl, 0.25)]
    parts = [(n, cf, raster([pg], hw)) for n, cf, pg in c["part"]]
    for a in d["annotations"]:
        if not a.get("damage") or not gp:
            continue
        dm = raster(gpolys(a), hw)
        if dm.sum() == 0:
            continue
        gi = max(range(len(gp)), key=lambda i: (gp[i][1] & dm).sum())
        if (gp[gi][1] & dm).sum() == 0:
            continue
        best, biou = None, 0.1
        for cl, cf, m in det:
            inter = (m & dm).sum()
            iou = inter / max((m | dm).sum(), 1)
            if iou >= biou:
                best, biou = (cl, m), iou
        r = dict(fn=f, gt=gp[gi][0], dtype=a["damage"], found=best is not None)
        for key, mask in (("gtm", dm), ("detm", best[1] if best else None)):
            if mask is None:
                continue
            area = max(mask.sum(), 1)
            r[key] = [(n, cf, float((pm & mask).sum()) / area) for n, cf, pm in parts if (pm & mask).any()]
        r["det_cls"] = best[0] if best else None
        recs.append(r)


def rule(ov, det_cls, c=None, f=None, use_det=False, gfb=False):
    if use_det and det_cls == "lamp broken":
        return "head_lamp"      # 램프 묶음으로만 셈
    if c is not None:
        lam = [(n, cv) for n, cf, cv in ov if n in LAMPS and cf >= c and cv > f]
        if lam:
            return max(lam, key=lambda t: t[1])[0]
    ok = [(n, cv) for n, cf, cv in ov if cf >= 0.25]
    if ok:
        return max(ok, key=lambda t: t[1])[0]
    if gfb:     # 11/18 추가 분석: 0.25 넘는 부위가 없고, 0.10 이상 후보가 모두 같은 묶음이면 그 묶음 (부위는 가장 많이 겹치는 후보)
        lo = [(n, cv) for n, cf, cv in ov if cf >= 0.10]
        if lo and len({GROUP[n] for n, _ in lo}) == 1:
            return max(lo, key=lambda t: t[1])[0]
    return None


def score(rs, key, **kw):
    pr = [(r["gt"], rule(r[key], r["det_cls"], **kw)) for r in rs if key in r]
    n = max(len(pr), 1)
    lamp = [p for g, p in pr if g in LAMPS]; non = [p for g, p in pr if g not in LAMPS]
    return dict(n=len(pr), 손상부위=100 * sum(g == p for g, p in pr) / n,
                묶음=100 * sum(p is not None and GROUP[g] == GROUP[p] for g, p in pr) / n,
                못정함=100 * sum(p is None for _, p in pr) / n,
                램프재현=100 * np.mean([p in LAMPS for p in lamp]) if lamp else None, 램프n=len(lamp),
                램프과잉=100 * np.mean([p in LAMPS for p in non]) if non else None)


def boot(rs, key, kw, B=300):      # 사진 단위로 다시 뽑음
    rng = np.random.default_rng(0)
    by = collections.defaultdict(list)
    for r in rs:
        by[r["fn"]].append(r)
    fs = sorted(by)
    vals = [score([r for i in rng.integers(0, len(fs), len(fs)) for r in by[fs[i]]], key, **kw) for _ in range(B)]
    out = {}
    for k in ("묶음", "램프재현", "램프과잉"):
        v = [x[k] for x in vals if x[k] is not None]
        out[k] = 2 * float(np.std(v)) if v else None
    return out


res = {"split": SPLIT, "손상수": len(recs), "검출기짝": 100 * np.mean([r["found"] for r in recs]),
       "검출기짝_종류별": {t: 100 * np.mean([r["found"] for r in recs if r["dtype"] == t]) for t in sorted({r["dtype"] for r in recs})},
       "검출기짝_램프": 100 * np.mean([r["found"] for r in recs if r["gt"] in LAMPS])}
res["정답마스크_R0"] = score(recs, "gtm")
res["검출기마스크_R0"] = score(recs, "detm")
res["검출기마스크_R0_2σ"] = boot(recs, "detm", {})
cands = {}
for use_det in (False, True):
    for c in (0.1, 0.25):
        for f in (0.0, 0.1, 0.2, 0.3):
            cands["L c%.2f f%.1f%s" % (c, f, " +D" if use_det else "")] = score(recs, "detm", c=c, f=f, use_det=use_det)
cands["R0 +D"] = score(recs, "detm", use_det=True)
res["후보"] = cands
base = res["검출기마스크_R0"]["묶음"]
ok = {k: v for k, v in cands.items() if v["램프재현"] is not None and v["램프과잉"] <= 3 and v["묶음"] >= base - 1}
res["조건통과"] = sorted(ok)
if ok:
    pick = max(ok, key=lambda k: ok[k]["램프재현"])
    res["선택"] = pick
    kw = dict(c=float(pick.split()[1][1:]), f=float(pick.split()[2][1:]), use_det="+D" in pick) if pick.startswith("L") else dict(use_det=True)
    res["선택_2σ"] = boot(recs, "detm", kw)
else:
    res["선택"] = "R0 유지 (조건 통과 후보 없음)"
res["추가_묶음대체"] = {"선택": score(recs, "detm", c=0.10, f=0.1), "선택+묶음대체": score(recs, "detm", c=0.10, f=0.1, gfb=True),
                      "선택+묶음대체_2σ": boot(recs, "detm", dict(c=0.10, f=0.1, gfb=True))}
json.dump(res, open(os.path.join(RESULTS_EXP, "part_pipeline_%s.json" % SPLIT), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
