# -*- coding: utf-8 -*-
"""CarDD 위에서 부품이 잡히는가 — 사전 등록: docs/analysis/부품분할_사전등록.txt

사용: python src/decision/parts_eval.py <부품 가중치 이름> [split=val]
      예) python src/decision/parts_eval.py parts_v8s_640_s42
출력: results/experiments/parts_eval_<가중치>.txt · 육안 확인용 그림 results/figures/parts_check_<가중치>/ (로컬 전용, 공개 금지)
"""
import os, sys, json, random, collections
import numpy as np, cv2
from pycocotools import mask as mu
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402

W_NAME = sys.argv[1]
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "val"
TARGET = ("dent", "scratch")
model = YOLO(os.path.join(MODELS, W_NAME + ".pt"))
gt = ek.GT(SPLIT)
FIG = os.path.join(FIGURES, "parts_check_" + W_NAME); os.makedirs(FIG, exist_ok=True)


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


n = assigned = cut = 0
part_cnt = collections.Counter(); per_type = collections.defaultdict(lambda: [0, 0, 0])
files = list(gt.files); random.seed(0); show = set(random.sample(files, 30))
for k, fn in enumerate(files):
    im = gt.imgs[fn]; H, W = im["height"], im["width"]
    anns = [a for a in gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]])) if gt.cats[a["category_id"]] in TARGET]
    if not anns and fn not in show:
        continue
    img = imread(os.path.join(IMAGES[SPLIT], fn))
    r = model.predict(img, imgsz=640, conf=0.25, verbose=False, device="cpu", retina_masks=True)[0]
    parts = []
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            parts.append((model.names[c], m))
    for a in anns:
        d = gt.coco.annToMask(a).astype(bool); da = d.sum()
        t = gt.cats[a["category_id"]]; n += 1; per_type[t][0] += 1
        best = max(((np.logical_and(d, m).sum() / da, nm, m) for nm, m in parts), default=(0, None, None), key=lambda x: x[0])
        if best[0] >= 0.5:
            assigned += 1; per_type[t][1] += 1; part_cnt[best[1]] += 1
            m = best[2]
            if m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any():
                cut += 1; per_type[t][2] += 1
    if fn in show:   # 육안 확인용 겹쳐 그리기
        vis = img.copy(); rng = np.random.default_rng(1)
        for nm, m in parts:
            col = rng.integers(60, 255, 3).tolist()
            vis[m > 0] = (0.55 * vis[m > 0] + 0.45 * np.array(col)).astype(np.uint8)
            ys, xs = np.nonzero(m)
            if len(xs):
                cv2.putText(vis, nm, (int(xs.mean()), int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for a in anns:
            cs, _ = cv2.findContours(gt.coco.annToMask(a), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cs, -1, (0, 0, 255), 2)
        cv2.imencode(".jpg", vis)[1].tofile(os.path.join(FIG, fn))
    if k % 100 == 0:
        print("  %d/%d" % (k, len(files)), flush=True)

L = ["%s · %s · dent·scratch 정답 %d개" % (W_NAME, SPLIT, n),
     "부품 특정률 %.1f%%  (부품 하나가 손상의 50%% 이상을 덮음)" % (assigned / n * 100),
     "부품 잘림률 %.1f%%  (특정된 부품이 사진 가장자리에 닿음 — 부품 일부만 보임)" % (cut / max(1, assigned) * 100),
     "유형별 (정답 · 특정 · 잘림): " + " · ".join("%s %d/%d/%d" % (t, *v) for t, v in per_type.items()),
     "특정된 부품: " + ", ".join("%s %d" % kv for kv in part_cnt.most_common()),
     "육안 확인 그림: %s (빨간 선 = 정답 손상)" % FIG]
txt = "\n".join(L); print(txt)
open(os.path.join(RESULTS_EXP, "parts_eval_%s.txt" % W_NAME), "w", encoding="utf-8").write(txt)
