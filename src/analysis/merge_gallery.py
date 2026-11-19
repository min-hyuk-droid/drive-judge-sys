# -*- coding: utf-8 -*-
"""뭉침 예측 육안 확인용 그림 (val, E2+M1-b, 신뢰도 0.35 이상, dent · scratch).

뭉침 = 예측 하나가 같은 유형 정답 2개 이상을 각각 30% 이상 덮음 (merge_dup_diag.py 와 같은 정의).
그림 한 장 = 사례 하나: 왼쪽 원본 확대, 오른쪽 정답(색마다 다른 정답) + 예측(빨강).
판정 (사람이 적음)
  A  떨어진 서로 다른 손상 2개 이상을 하나로 그림 → 모양으로 쪼개면 됨
  B  이어진 손상 하나인데 정답이 부품 경계(문 / 펜더 등)에서 나눔 → 부품 경계를 알아야 함
  C  애매 · 정답 라벨이 이상함
출력 results/figures/merge_review/ (CarDD 사진이 들어 있어 로컬 전용) + 판정표.csv
"""
import json, os, sys, csv
import numpy as np
import cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "decision"))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402
from decide import TAU_AREA  # noqa: E402

N_SHOW, SEED = 30, 0
OUT = os.path.join(RESULTS, "figures", "merge_review")
os.makedirs(OUT, exist_ok=True)
COLORS = [(0, 200, 0), (255, 200, 0), (0, 220, 255), (255, 0, 255), (0, 128, 255), (180, 255, 120)]   # BGR

gt = ek.GT("val")
cache = json.load(open(os.path.join(CACHE, "cache_val_ens_E2_m1b.json")))
_, res = ek.run_pipeline(cache, gt, tau=0.25, need_rle=True)
by = {}
for r in res:
    if r["score"] >= TAU_AREA:
        by.setdefault(r["image_id"], []).append(r)

cases = []
for fn in gt.files:
    im = gt.imgs[fn]
    anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
    for c in ("dent", "scratch"):
        G = [gt.coco.annToRLE(a) for a in anns if gt.cats[a["category_id"]] == c]
        Ps = [p for p in by.get(im["id"], []) if gt.cats[p["category_id"]] == c]
        if not G or not Ps:
            continue
        P = [dict(p["segmentation"], counts=p["segmentation"]["counts"].encode()) for p in Ps]
        cov = np.array(mu.iou(G, P, [1] * len(P))).reshape(len(G), len(P)).T
        for i in range(len(P)):
            js = np.nonzero(cov[i] >= 0.3)[0]
            if len(js) >= 2:
                cases.append(dict(fn=fn, cls=c, conf=Ps[i]["score"], pred=P[i], gts=[G[j] for j in js],
                                  cov=[float(cov[i, j]) for j in js], others=[G[j] for j in range(len(G)) if j not in js]))
print("뭉침 사례 %d개" % len(cases))
rng = np.random.default_rng(SEED)
pick = sorted(rng.choice(len(cases), min(N_SHOW, len(cases)), replace=False).tolist())


def outline(img, m, color, th):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, color, th)


rows = []
for k, ci in enumerate(pick, 1):
    cs = cases[ci]
    path = os.path.join(IMAGES["val"], cs["fn"])
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    pm = mu.decode(cs["pred"]).astype(bool)
    gms = [mu.decode(g).astype(bool) for g in cs["gts"]]
    allm = pm.copy()
    for g in gms: allm |= g
    ys, xs = np.nonzero(allm)
    pad = int(0.25 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 30)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad); y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
    raw = img[y0:y1, x0:x1].copy()
    ov = img.copy()
    red = np.zeros_like(img); red[pm] = (0, 0, 255)
    ov = cv2.addWeighted(ov, 1.0, red, 0.35, 0)
    th = max(2, int(max(x1 - x0, y1 - y0) / 250))
    for g in [mu.decode(o).astype(bool) for o in cs["others"]]:
        outline(ov, g, (160, 160, 160), th)                        # 이 예측과 상관없는 같은 유형 정답 (회색)
    for j, g in enumerate(gms):
        outline(ov, g, COLORS[j % len(COLORS)], th + 1)
        yy, xx = np.nonzero(g); cv2.putText(ov, "G%d" % (j + 1), (int(xx.mean()), int(yy.mean())),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6 + th * 0.25, COLORS[j % len(COLORS)], th + 1)
    outline(ov, pm, (0, 0, 255), th)
    ov = ov[y0:y1, x0:x1]
    s = 520 / max(raw.shape[:2])
    raw = cv2.resize(raw, None, fx=s, fy=s); ov = cv2.resize(ov, None, fx=s, fy=s)
    bar = np.full((40, raw.shape[1] * 2 + 10, 3), 255, np.uint8)
    title = "#%02d  %s  %s  pred conf %.2f  covers %d GT" % (k, cs["fn"], cs["cls"], cs["conf"], len(gms))
    cv2.putText(bar, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    canvas = np.full((raw.shape[0], raw.shape[1] * 2 + 10, 3), 255, np.uint8)
    canvas[:, :raw.shape[1]] = raw; canvas[:, raw.shape[1] + 10:] = ov
    canvas = np.vstack([bar, canvas])
    name = "%02d_%s_%s.png" % (k, os.path.splitext(cs["fn"])[0], cs["cls"])
    cv2.imencode(".png", canvas)[1].tofile(os.path.join(OUT, name))
    rows.append(dict(번호=k, 그림=name, 사진=cs["fn"], 유형=cs["cls"], 덮은정답수=len(gms),
                     덮은비율=" / ".join("%.0f%%" % (v * 100) for v in cs["cov"]), 판정_ABC="", 메모=""))

with open(os.path.join(OUT, "판정표.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("저장:", OUT, len(rows), "장")
