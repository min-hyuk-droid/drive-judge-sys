# -*- coding: utf-8 -*-
"""AI Hub 추가 학습 파일럿 평가 — 사전등록 docs/analysis/AIHub_추가학습_파일럿_사전등록.txt

R0-a (cardd_v8s_640_s42) vs P-A (cardd_aihub_pilot_last), 같은 코드로 예측 (단일 모델, 640, 신뢰도 0.05 이상 저장).
  AI Hub 검사 400장 (data/aihub_pilot/split.json 의 test) · CarDD val 810장
지표는 aihub_eval.py 정의 그대로 (신뢰도 0.25). 노이즈 = 짝지은 사진 단위 부트스트랩 2σ (1,000회).
사용  python src/analysis/aihub_pilot_eval.py            (P-A 가중치가 없으면 R0-a 만 재고 끝냄)
출력  results/experiments/aihub_pilot_eval.json · 화면 표
"""
import json, os, sys
import numpy as np
from pycocotools import mask as mu  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import *  # noqa: F401,F403,E402
import aihub_eval as E  # noqa: E402
import evalkit as ek  # noqa: E402

MODELS_CMP = {"R0-a": "cardd_v8s_640_s42", "P-A": "cardd_aihub_pilot_last"}
TEST = json.load(open(os.path.join(DATA, "aihub_pilot", "split.json")))["test"]
AIHUB_IMG = os.path.join(EXTERNAL, "aihub581_sample", "원천데이터", "TS_damage", "damage")


def predict(weight, paths, out):
    if os.path.exists(out):
        return json.load(open(out, encoding="utf-8"))
    from ultralytics import YOLO
    import run_photo as rp  # imread (한글 경로)
    m = YOLO(os.path.join(MODELS, weight + ".pt"))
    names = {i: n.replace("_", " ").strip().lower() for i, n in m.names.items()}
    res = {}
    for k, p in enumerate(paths):
        r = m.predict(rp.imread(p), imgsz=640, conf=0.05, iou=0.7, max_det=100, verbose=False, device="cpu")[0]
        items = []
        if r.boxes is not None and len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
            polys = r.masks.xy if r.masks is not None else [None] * len(xy)
            for i in range(len(xy)):
                pg = polys[i]
                if pg is not None and len(pg) >= 3:
                    items.append([names[cl[i]], float(cf[i]), [float(v) for v in xy[i]], [float(v) for v in pg.reshape(-1)]])
        res[os.path.basename(p)] = items
        if k % 100 == 0:
            print("   %s %d/%d" % (weight, k, len(paths)), flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"))
    return res


def cardd_imgs(cache):
    gt = ek.GT("val"); imgs = []
    for fn in gt.files:
        im = gt.imgs[fn]; H, W = im["height"], im["width"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        imgs.append(dict(fn=fn, src="cardd", gts=[(E.GROUP.get(gt.cats[a["category_id"]], "tire"), gt.coco.annToRLE(a)) for a in anns],
                         preds=E.pred_list(cache.get(fn, []), H, W)))
    return imgs


def paired(rows_a, rows_b, n=1000, seed=0):
    """두 모델 차이(b − a) 와 짝지은 2σ. 지표: 사진 속 유형 찾기 · 손상 IoU0.1."""
    rng = np.random.default_rng(seed); N = len(rows_a); out = {}
    sa, sb = E.summarize(rows_a), E.summarize(rows_b)
    for g in E.GROUPS:
        if g not in sa:
            continue
        for k in ("사진유형찾기", "손상IoU01"):
            d0 = sb[g][k] - sa[g][k]; ds = []
            for _ in range(n):
                idx = rng.integers(0, N, N)
                a = E.summarize([rows_a[i] for i in idx]); b = E.summarize([rows_b[i] for i in idx])
                if g in a and g in b:
                    ds.append(b[g][k] - a[g][k])
            out[(g, k)] = (sa[g][k], sb[g][k], d0, 2 * float(np.std(ds)))
    return out


if __name__ == "__main__":
    have = {k: w for k, w in MODELS_CMP.items() if os.path.exists(os.path.join(MODELS, w + ".pt"))}
    rows = {}
    for k, w in have.items():
        ca = predict(w, [os.path.join(AIHUB_IMG, f) for f in TEST], os.path.join(CACHE, "cache_aihubtest_%s.json" % w))
        cc = predict(w, [os.path.join(IMAGES["val"], f) for f in ek.GT("val").files], os.path.join(CACHE, "cache_val_single_%s.json" % w))
        rows[k] = {"AI Hub 검사 400": [E.per_image(im) for im in E.load_aihub(ca)],
                   "CarDD val": [E.per_image(im) for im in cardd_imgs(cc)]}
        for s, r in rows[k].items():
            t = E.summarize(r)
            print("%s | %s | " % (k, s) + "  ".join("%s %.1f" % (g, t[g]["사진유형찾기"]) for g in E.GROUPS if g in t),
                  "| 정답 밖 예측 %.2f/장" % t["정답밖예측_장당"])
    if len(have) < 2:
        print("P-A 가중치(models/%s.pt) 가 아직 없음 — R0-a 만 잼" % MODELS_CMP["P-A"]); sys.exit()
    res = {}
    for s in ("AI Hub 검사 400", "CarDD val"):
        pr = paired(rows["R0-a"][s], rows["P-A"][s])
        print("\n== %s  사진 속 유형 찾기 (R0-a → P-A, 차이 ± 짝지은 2σ)" % s)
        for g in E.GROUPS:
            if (g, "사진유형찾기") in pr:
                a, b, d, sd = pr[(g, "사진유형찾기")]; a2, b2, d2, sd2 = pr[(g, "손상IoU01")]
                print("  %-8s %5.1f → %5.1f  (%+5.1f ±%4.1f)   손상 IoU0.1 %5.1f → %5.1f (%+5.1f ±%4.1f)" % (g, a, b, d, sd, a2, b2, d2, sd2))
        res[s] = {"%s|%s" % k: v for k, v in pr.items()}
    json.dump(res, open(os.path.join(RESULTS, "experiments", "aihub_pilot_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
