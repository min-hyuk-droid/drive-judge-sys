# -*- coding: utf-8 -*-
"""부위 모델 판정 — 사전등록 docs/analysis/부위모델_사전등록.txt 3절 (검사 5%, 한 번)

주 지표 1  손상 → 부위 정확도 (정답 손상 다각형마다, 예측 부품 중 가장 많이 겹치는 것의 부위가 정답 부위와 같은가. 안 겹치면 '못 정함' = 틀림)
주 지표 2  판정 묶음 정확도 (범퍼 / 패널 / 램프 / 미러 / 휠)
보조       못 정함 비율, 부위별 정확도, 여러 부품에 걸친 손상 사진에서 손상 부품 수 맞힌 비율, 사진 단위 부트스트랩 2σ
합격선     묶음 ≥ 90% · 손상→부위 ≥ 80% · 못 정함 ≤ 10%
사용  python -I src/analysis/part_eval.py [가중치 이름=aihubpart_v8s_640_last] [--split test|val]
출력  results/experiments/part_eval_<split>.json
"""
import json, os, sys, collections
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, MODELS, RESULTS_EXP  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
W = args[0] if args else "aihubpart_v8s_640_last"
SPLIT = "val" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "val" else "test"
D = os.path.join(DATA, "aihub_part")
L = json.load(open(os.path.join(D, "lists.json"), encoding="utf-8"))
PART_MAP, NAMES = L["part_map"], L["names"]
GROUP = {"front_bumper": "범퍼", "rear_bumper": "범퍼", "front_fender": "패널", "rear_fender": "패널", "front_door": "패널",
         "rear_door": "패널", "bonnet": "패널", "trunk_lid": "패널", "rocker_panel": "패널",
         "head_lamp": "램프", "rear_lamp": "램프", "side_mirror": "미러", "front_wheel": "휠", "rear_wheel": "휠"}
SC, CONF = 4, 0.25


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


def part_name(p):
    return PART_MAP.get(p.split("(")[0].strip()) if p else None


from ultralytics import YOLO  # noqa: E402
m = YOLO(os.path.join(MODELS, W + ".pt"))
names = {i: n for i, n in m.names.items()}
rows = []   # 사진마다 [(정답 부위, 예측 부위 or None), ...] + 걸친 부품 수 (정답, 예측)
files = sorted(os.listdir(os.path.join(D, "images", SPLIT)))
for k, f in enumerate(files):
    s = os.path.splitext(f)[0]
    d = json.load(open(os.path.join(D, "json", SPLIT, s + ".json"), encoding="utf-8"))
    H, Wd = d["images"]["height"], d["images"]["width"]; hw = (H // SC + 1, Wd // SC + 1)
    gp = [(part_name(a["part"]), raster(polys(a), hw)) for a in d["annotations"] if a.get("part")]
    gp = [(n, mm) for n, mm in gp if n]
    img = cv2.imdecode(np.fromfile(os.path.join(D, "images", SPLIT, f), np.uint8), cv2.IMREAD_COLOR)
    r = m.predict(img, imgsz=640, conf=CONF, verbose=False, device="cpu")[0]
    pp = []
    if r.masks is not None:
        for c, xy in zip(r.boxes.cls.cpu().numpy().astype(int), r.masks.xy):
            if len(xy) >= 3:
                pp.append((names[c], raster([xy], hw)))
    pairs, g_hit, p_hit = [], set(), set()
    for a in d["annotations"]:
        if not a.get("damage"):
            continue
        dm = raster(polys(a), hw)
        if dm.sum() == 0 or not gp:
            continue
        gi = max(range(len(gp)), key=lambda i: (gp[i][1] & dm).sum())
        if (gp[gi][1] & dm).sum() == 0:
            continue                                    # 정답 부위 없는 손상은 뺌 (사전등록 3절)
        g_hit.add(gp[gi][0])
        if pp:
            pi = max(range(len(pp)), key=lambda i: (pp[i][1] & dm).sum())
            pn = pp[pi][0] if (pp[pi][1] & dm).sum() > 0 else None
        else:
            pn = None
        if pn:
            p_hit.add(pn)
        pairs.append((gp[gi][0], pn))
    rows.append(dict(fn=s, pairs=pairs, n_gt_parts=len(g_hit), n_pred_parts=len(p_hit)))
    if k % 500 == 0:
        print("  %d/%d" % (k, len(files)), flush=True)


def stats(rs):
    pr = [p for r in rs for p in r["pairs"]]; n = max(len(pr), 1)
    acc = sum(g == p for g, p in pr) / n
    gacc = sum(p is not None and GROUP[g] == GROUP[p] for g, p in pr) / n
    none = sum(p is None for _, p in pr) / n
    multi = [r for r in rs if r["n_gt_parts"] >= 2]
    return dict(손상수=len(pr), 손상부위=100 * acc, 묶음=100 * gacc, 못정함=100 * none,
                여러부품사진=len(multi), 여러부품_수맞음=100 * np.mean([r["n_gt_parts"] == r["n_pred_parts"] for r in multi]) if multi else None)


res = {"가중치": W, "split": SPLIT, "사진": len(rows), "전체": stats(rows)}
rng = np.random.default_rng(0)
bs = [stats([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(500)]
res["2σ"] = {k: 2 * float(np.std([b[k] for b in bs])) for k in ("손상부위", "묶음", "못정함")}
per = collections.defaultdict(list)
for r in rows:
    for g, p in r["pairs"]:
        per[g].append(g == p)
res["부위별"] = {g: dict(n=len(v), 정확도=100 * np.mean(v)) for g, v in sorted(per.items(), key=lambda t: -len(t[1]))}
conf = collections.Counter((g, p or "못정함") for r in rows for g, p in r["pairs"] if g != p)
res["자주틀림"] = [(f"{g}→{p}", n) for (g, p), n in conf.most_common(15)]
t = res["전체"]
res["합격"] = bool(t["묶음"] >= 90 and t["손상부위"] >= 80 and t["못정함"] <= 10)
json.dump(res, open(os.path.join(RESULTS_EXP, "part_eval_%s.json" % SPLIT), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
