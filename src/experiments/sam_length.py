# -*- coding: utf-8 -*-
"""SAM 마스크 길이 오차 시험 — 사전등록 docs/analysis/SAM_길이오차_사전등록.txt

사용  python -I src/experiments/sam_length.py <val3k|val3kB|cardd> <사진 수, 0=전체> <sam2.1_t.pt|sam2.1_b.pt> [검출기=cardd_s3_last]
비교  같은 손상 · 같은 박스에서 마스크만 바꿈 (사진 단위 짝지은 부트스트랩)
  YOLO     검출기 마스크 (기준)
  박스     YOLO 박스 → SAM
  박스+점  YOLO 박스 + YOLO 마스크 안쪽 한 점 → SAM
  점       YOLO 마스크 안쪽 한 점 → SAM (후보 3개 중 점수 1위)
  정답박스 정답 마스크의 박스 → SAM. 검출이 완벽해도 SAM 이 어디까지 그리는지 보는 상한
짝짓기  정답마다 같은 묶음 예측 중 박스 IoU 가 가장 큰 것 (0.1 이상). 마스크 IoU 를 안 써서 어느 쪽 마스크에도 유리하지 않음.
오차    예측 길이 / 정답 길이 = r, |log r| 의 분위를 ±% 로 환산. 화소 비율이라 카드가 필요 없음.
출력    results/experiments/sam_length_<set>_<sam>_<검출기>.json (행 · 마스크)
"""
import json, os, sys, time
import numpy as np, cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "analysis")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, CACHE, IMAGES, MODELS, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import evalkit as ek  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SET, N, SAMW = sys.argv[1], int(sys.argv[2]), sys.argv[3]
W = sys.argv[4] if len(sys.argv) > 4 else "cardd_s3_last"
TH = json.load(open(os.path.join(RESULTS_EXP, "aihub_s2_eval.json"), encoding="utf-8"))["문턱값"]
TH = json.load(open(os.path.join(RESULTS_EXP, "aihub_test_th.json"), encoding="utf-8")) if W == "cardd_s4_last" else TH[{"cardd_s3_last": "S3", "cardd_s2_last": "S2", "cardd_v8s_640_s42": "R0-a"}[W]]  # S4 = 최종 고정 문턱값
ARMS = ["YOLO", "박스", "박스+점", "점", "정답박스"]


def length_px(rle):
    """decide.py 의 length_px 와 같은 계산 (볼록 껍질 위 가장 먼 두 점)."""
    cs, _ = cv2.findContours(mu.decode(rle).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    h = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float64)
    return float(np.sqrt(((h[:, None] - h[None]) ** 2).sum(-1)).max())


def enc(m):
    return mu.encode(np.asfortranarray(np.asarray(m, np.uint8)))


def box_iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def inner_point(rle):
    d = cv2.distanceTransform(mu.decode(rle).astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return [float(x), float(y)]


def band(r, q):
    return float(np.exp(np.percentile(np.abs(np.log(np.asarray(r))), q)) - 1) * 100


def load():
    if SET == "cardd":
        gt = ek.GT("val")
        cache = json.load(open(os.path.join(CACHE, "cache_val_single_%s.json" % W), encoding="utf-8"))
        imgs = []
        for fn in gt.files:
            im = gt.imgs[fn]; anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
            imgs.append(dict(fn=fn, path=os.path.join(IMAGES["val"], fn), H=im["height"], W=im["width"], raw=cache.get(fn, []),
                             gts=[(E.GROUP.get(gt.cats[a["category_id"]], "tire"), gt.coco.annToRLE(a)) for a in anns]))
        return imgs
    D = os.path.join(DATA, "aihub_full", SET)
    cache = json.load(open(os.path.join(CACHE, "cache_aihub%s_%s.json" % (SET, W)), encoding="utf-8"))
    E.LBL = os.path.join(D, "labels"); E.TAU = 2.0  # 정답만 읽음. 예측은 아래에서 문턱값으로 자름
    imgs = []
    for im in E.load_aihub(cache):
        p = os.path.join(D, "images", im["fn"]); h, w = mu.decode(im["gts"][0][1]).shape if im["gts"] else (0, 0)
        imgs.append(dict(fn=im["fn"], path=p, H=h, W=w, raw=cache[im["fn"]], gts=im["gts"]))
    return imgs


def match(im):
    """정답별 짝. preds = 문턱값 넘은 같은 묶음 예측. 반환 (정답 번호, 예측 번호) 목록."""
    preds = []
    for cls, conf, box, poly in im["raw"]:
        g = E.GROUP.get(cls)
        if g is not None and conf >= TH[g]:
            r = E.rle(ek._polys(poly), im["H"], im["W"])
            if r is not None:
                preds.append(dict(g=g, conf=conf, box=box, rle=r))
    gts = [(g, r) for g, r in im["gts"] if g in E.GROUPS]
    pairs = []
    for i, (g, r) in enumerate(gts):
        x, y, w, h = mu.toBbox(r).tolist(); b = [x, y, x + w, y + h]
        c = [(box_iou(b, p["box"]), j) for j, p in enumerate(preds) if p["g"] == g]
        if c and max(c)[0] >= 0.1:
            pairs.append((i, max(c)[1], b))
    return preds, gts, pairs


imgs = load()
imgs = [im for im in imgs if im["gts"]]
order = np.random.default_rng(0).permutation(len(imgs))
imgs = [imgs[i] for i in (order[:N] if N else order)]

from ultralytics.models.sam import SAM2Predictor  # noqa: E402
os.chdir(MODELS)
sam = SAM2Predictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024, model=SAMW, save=False, verbose=False, device="cpu"))


def run(**kw):
    """점수로 걸러지면 프롬프트와 순서가 어긋나므로 거르지 않음 (9/28 sam_refine.py 는 이 때문에 일부가 어긋났음)."""
    sam.args.conf = -1e9
    r = sam(**kw)[0]
    return r.masks.data.cpu().numpy().astype(np.uint8), r.boxes.data[:, 4].cpu().numpy()


rows, saved, t0 = [], {}, time.time()
for k, im in enumerate(imgs):
    preds, gts, pairs = match(im)
    if pairs:
        bgr = cv2.imdecode(np.fromfile(im["path"], np.uint8), cv2.IMREAD_COLOR)
        assert bgr.shape[:2] == (im["H"], im["W"]), im["fn"]
        sam.set_image(bgr)
        use = sorted({j for _, j, _ in pairs}); pos = {j: n for n, j in enumerate(use)}
        boxes = [preds[j]["box"] for j in use]; pts = [inner_point(preds[j]["rle"]) for j in use]
        lab = np.ones(len(use), int)
        m_box, _ = run(bboxes=boxes)
        m_bp, _ = run(bboxes=boxes, points=pts, labels=lab)
        m3, s3 = run(points=pts, labels=lab, multimask_output=True)
        m3 = m3.reshape(len(use), 3, im["H"], im["W"]); best = s3.reshape(len(use), 3).argmax(1)
        m_gt, _ = run(bboxes=[b for _, _, b in pairs])
        sam.reset_image()
        assert len(m_box) == len(m_bp) == len(use) and len(m_gt) == len(pairs)
        for n, (i, j, _) in enumerate(pairs):
            g, gr = gts[i]; lg = length_px(gr)
            if lg <= 0:
                continue
            q = pos[j]
            ms = {"YOLO": preds[j]["rle"], "박스": enc(m_box[q]), "박스+점": enc(m_bp[q]), "점": enc(m3[q, best[q]]), "정답박스": enc(m_gt[n])}
            rows.append(dict(fn=im["fn"], k=k, g=g, conf=preds[j]["conf"], lg=lg,
                             **{"L_" + a: length_px(ms[a]) for a in ARMS}, **{"I_" + a: float(mu.iou([ms[a]], [gr], [0])[0, 0]) for a in ARMS}))
            saved.setdefault(im["fn"], []).append(dict(g=g, box=preds[j]["box"], gt={"size": gr["size"], "counts": gr["counts"].decode() if isinstance(gr["counts"], bytes) else gr["counts"]},
                                                        **{a: ms[a]["counts"].decode() for a in ARMS}, size=ms["박스"]["size"]))
    if (k + 1) % 20 == 0:
        el = time.time() - t0
        print("  %d/%d (%.0f초, 남은 %.0f분, 손상 %d)" % (k + 1, len(imgs), el, el / (k + 1) * (len(imgs) - k - 1) / 60, len(rows)), flush=True)


def stats(R, a):
    r = np.maximum([x["L_" + a] for x in R], 1.0) / np.array([x["lg"] for x in R])
    return dict(n=len(R), 중앙값=band(r, 50), p90=band(r, 90), 비율중앙값=float(np.median(r)), IoU중앙값=float(np.median([x["I_" + a] for x in R])))


def paired(R, a, n=500):
    by = {}
    for x in R:
        by.setdefault(x["k"], []).append(x)
    ks = list(by); rng = np.random.default_rng(0); d = []
    for _ in range(n):
        S = [x for i in rng.integers(0, len(ks), len(ks)) for x in by[ks[i]]]
        A, B = stats(S, a), stats(S, "YOLO")
        d.append((A["중앙값"] - B["중앙값"], A["p90"] - B["p90"], A["IoU중앙값"] - B["IoU중앙값"]))
    return 2 * np.std(d, axis=0).astype(float)


res = dict(사진=len(imgs), 문턱값=TH, 묶음={})
print("\n[%s] %s · 검출기 %s · 사진 %d · 손상 %d · %.0f분" % (SET, SAMW, W, len(imgs), len(rows), (time.time() - t0) / 60))
for g in E.GROUPS + ["전체"]:
    R = rows if g == "전체" else [x for x in rows if x["g"] == g]
    if not R:
        continue
    base = stats(R, "YOLO"); res["묶음"][g] = {}
    print("== %s (손상 %d)   팔 | 오차 중앙값 ±%% · 90%% 폭 ±%% · 길이 비율 중앙값 · IoU 중앙값 | YOLO 대비 중앙값 · 90%% 폭 · IoU (±2σ)" % (g, len(R)))
    for a in ARMS:
        s = stats(R, a)
        if a == "YOLO":
            print("  %-6s %5.1f  %6.1f  %5.2f  %.3f" % (a, s["중앙값"], s["p90"], s["비율중앙값"], s["IoU중앙값"])); res["묶음"][g][a] = s; continue
        e = paired(R, a)
        print("  %-6s %5.1f  %6.1f  %5.2f  %.3f | %+5.1f ±%4.1f  %+6.1f ±%5.1f  %+.3f ±%.3f" % (
            a, s["중앙값"], s["p90"], s["비율중앙값"], s["IoU중앙값"], s["중앙값"] - base["중앙값"], e[0], s["p90"] - base["p90"], e[1], s["IoU중앙값"] - base["IoU중앙값"], e[2]))
        res["묶음"][g][a] = dict(s, 차2σ=e.tolist())

# 노이즈 실측: 의미 없는 변화 = 사진을 무작위 반으로 나눈 두 묶음의 기준선 차이
ks = sorted({x["k"] for x in rows}); rng = np.random.default_rng(1); hd = []
for _ in range(200):
    p = rng.permutation(ks); h = set(p[:len(p) // 2].tolist())
    A = [x for x in rows if x["k"] in h]; B = [x for x in rows if x["k"] not in h]
    a, b = stats(A, "YOLO"), stats(B, "YOLO"); hd.append((abs(a["중앙값"] - b["중앙값"]), abs(a["p90"] - b["p90"])))
res["반분노이즈"] = dict(중앙값=float(np.median([h[0] for h in hd])), p90=float(np.median([h[1] for h in hd])))
print("반으로 나눈 기준선 차이(중앙값 기준): 오차 중앙값 %.1f%%p · 90%% 폭 %.1f%%p" % (res["반분노이즈"]["중앙값"], res["반분노이즈"]["p90"]))
res["행"] = rows
tag = "%s_%s_%s" % (SET, os.path.splitext(SAMW)[0].replace(".", ""), W)
json.dump(res, open(os.path.join(RESULTS_EXP, "sam_length_%s.json" % tag), "w", encoding="utf-8"), ensure_ascii=False, default=float)
json.dump(saved, open(os.path.join(CACHE, "sam_masks_%s.json" % tag), "w"), separators=(",", ":"))
print("저장", tag)
