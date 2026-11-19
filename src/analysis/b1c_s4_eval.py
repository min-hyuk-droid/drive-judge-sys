# -*- coding: utf-8 -*-
"""B1-C 를 S4+s4b(+M1-b) 위에서 재확인 — 사전등록 docs/analysis/B1C_S4_재확인_사전등록.txt

1) 적용: 예측 마스크 ≥128² 에 B1-C → cache_*_b1c.json (박스 · 신뢰도는 그대로, 마스크는 가장 큰 조각의 폴리곤)
2) 평가: 정답 M/L 마다 같은 묶음 · TH_OUT 이상 예측을 박스 IoU 로 짝지어, B1-C 전후 마스크 IoU · 길이 오차 비교 (사진 단위 짝지은 2σ)
3) CarDD val mask AP 논문 구간 (보조)
사용  python -E -s src/analysis/b1c_s4_eval.py
"""
import contextlib, io, json, os, sys, time
import numpy as np, cv2, torch
from pycocotools import mask as mu
from pycocotools.cocoeval import COCOeval

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "experiments"), os.path.join(HERE, "..", "decision"), os.path.join(HERE, "..", "refine")):
    sys.path.insert(0, p)
from paths import CACHE, DATA, IMAGES, MODELS, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import evalkit as ek  # noqa: E402
import run_photo as rp  # noqa: E402
import b1c  # noqa: E402
from decide import TH_OUT  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(max(1, os.cpu_count() - 1))
FULL = os.path.join(DATA, "aihub_full")
SETS = {"CarDD val": ("cache_val_ens_S4s4b_m1b", IMAGES["val"]),
        "AI Hub val3k": ("cache_aihubval3k_ens_S4s4b", os.path.join(FULL, "val3k", "images")),
        "AI Hub val3kB": ("cache_aihubval3kB_ens_S4s4b", os.path.join(FULL, "val3kB", "images"))}
net = b1c.RefineNet()
sd = torch.load(os.path.join(MODELS, "refine_b1c_256.pt"), map_location="cpu", weights_only=True)
net.load_state_dict(sd["net"] if isinstance(sd, dict) and "net" in sd else sd, strict=True); net.eval()
DEV = torch.device("cpu")


def apply(name, img_dir):
    out = os.path.join(CACHE, name + "_b1c.json")
    if os.path.exists(out):
        return json.load(open(out))
    cache = json.load(open(os.path.join(CACHE, name + ".json"))); res = {}; n = 0; t0 = time.time()
    for k, (fn, preds) in enumerate(cache.items()):
        img = None; new = []
        for cls, conf, box, poly in preds:
            shown_only = "aihub" in name   # AI Hub 는 평가가 표시 문턱값 이상만 쓰므로 그것만 다시 그림 (CarDD 는 mask AP 때문에 전부)
            if len(poly) < 6 or cls not in b1c.ORDER or (shown_only and conf < TH_OUT.get(cls, 0.25)) or cv2.contourArea(np.array(poly, np.float32).reshape(-1, 2)) < 128 ** 2:
                new.append([cls, conf, box, poly]); continue
            if img is None:
                img = rp.imread(os.path.join(img_dir, fn)); H, W = img.shape[:2]
            m = b1c.refine_b1c(img, b1c.polygon_to_mask(poly, H, W), cls, net, DEV)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                new.append([cls, conf, box, poly]); continue
            c = max(cs, key=cv2.contourArea).reshape(-1, 2)
            new.append([cls, conf, box, [float(v) for v in c.reshape(-1)]] if len(c) >= 3 else [cls, conf, box, poly]); n += 1
        res[fn] = new
        if k % 500 == 0:
            print("  %s %d/%d · 다시 그림 %d (%.0f초)" % (name, k, len(cache), n, time.time() - t0), flush=True)
    json.dump(res, open(out, "w"))
    print("  %s 끝: 다시 그린 마스크 %d개, %.0f초" % (name, n, time.time() - t0), flush=True)
    return res


def length_px(r):
    cs, _ = cv2.findContours(mu.decode(r).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    h = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float64)
    return float(np.sqrt(((h[:, None] - h[None]) ** 2).sum(-1)).max())


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def gts_of(setname, cache):
    """사진마다 [(묶음, rle, H, W)] — CarDD 는 COCO, AI Hub 는 aihub_eval.load_aihub."""
    if setname == "CarDD val":
        gt = ek.GT("val"); out = {}
        for fn in gt.files:
            im = gt.imgs[fn]
            anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
            out[fn] = ([(E.GROUP.get(gt.cats[a["category_id"]]), gt.coco.annToRLE(a)) for a in anns], im["height"], im["width"])
        return out
    E.LBL = os.path.join(FULL, "val3k" if setname.endswith("val3k") else "val3kB", "labels")
    E.TAU = 1.1   # 예측은 안 읽음
    out = {}
    for im in E.load_aihub(cache):
        H, W = mu.decode(im["gts"][0][1]).shape if im["gts"] else (0, 0)
        out[im["fn"]] = (im["gts"], H, W)
    return out


def rows_for(setname, before, after):
    G = gts_of(setname, before); rows = {}
    for fn, (gts, H, W) in G.items():
        if not gts:
            continue
        r = []
        pb = [p for p in before.get(fn, []) if E.GROUP.get(p[0]) and p[1] >= TH_OUT.get(p[0], 0.25)]
        pa = {(p[0], p[1], tuple(p[2])): p for p in after.get(fn, [])}
        for g, grle in gts:
            if g is None:
                continue
            area = float(mu.area(grle))
            b = "M" if 128 ** 2 <= area < 256 ** 2 else "L" if area >= 256 ** 2 else None
            if b is None:
                continue
            gb = mu.toBbox(grle); gb = [gb[0], gb[1], gb[0] + gb[2], gb[1] + gb[3]]
            cand = [(box_iou(p[2], gb), p) for p in pb if E.GROUP.get(p[0]) == g]
            cand = [c for c in cand if c[0] >= 0.1]
            if not cand:
                continue
            p = max(cand, key=lambda c: c[0])[1]
            q = pa.get((p[0], p[1], tuple(p[2])), p)
            rb, ra = E.rle(ek._polys(p[3]), H, W), E.rle(ek._polys(q[3]), H, W)
            if rb is None or ra is None:
                continue
            lg = length_px(grle)
            if lg <= 0:
                continue
            iou_b = float(mu.iou([rb], [grle], [0])[0][0]); iou_a = float(mu.iou([ra], [grle], [0])[0][0])
            r.append((g, b, iou_b, iou_a, abs(np.log(max(length_px(rb), 1) / lg)), abs(np.log(max(length_px(ra), 1) / lg))))
        if r:
            rows[fn] = r
    return rows


pct = lambda x: 100 * (np.exp(x) - 1)


def summarize(rows, key):
    fns = list(rows); rng = np.random.default_rng(0); BS = [rng.integers(0, len(fns), len(fns)) for _ in range(500)]
    out = {}
    for b in ("M", "L"):
        def stat(sel):
            v = np.array([x[2:] for f in sel for x in rows[f] if x[1] == b], dtype=float).reshape(-1, 4)
            if len(v) == 0:
                return None
            return dict(n=len(v), iou_b=100 * v[:, 0].mean(), iou_a=100 * v[:, 1].mean(),
                        med_b=pct(np.median(v[:, 2])), med_a=pct(np.median(v[:, 3])),
                        p90_b=pct(np.quantile(v[:, 2], .9)), p90_a=pct(np.quantile(v[:, 3], .9)))
        s = stat(fns)
        if s is None:
            continue
        bs = [stat([fns[i] for i in idx]) for idx in BS]; bs = [x for x in bs if x]
        for k, (a, c) in dict(iou=("iou_a", "iou_b"), med=("med_a", "med_b"), p90=("p90_a", "p90_b")).items():
            s[k + "_d"] = s[a] - s[c]; s[k + "_2s"] = 2 * float(np.std([x[a] - x[c] for x in bs]))
        out[b] = s
        print("  %-14s %s  손상 %4d | 마스크 IoU %.1f → %.1f (%+.2f ±%.2f) | 길이 중앙값 ±%.1f → ±%.1f%% (%+.1f ±%.1f) | 90%% ±%.1f → ±%.1f%% (%+.1f ±%.1f)" % (
            key, b, s["n"], s["iou_b"], s["iou_a"], s["iou_d"], s["iou_2s"], s["med_b"], s["med_a"], s["med_d"], s["med_2s"],
            s["p90_b"], s["p90_a"], s["p90_d"], s["p90_2s"]), flush=True)
    return out


def paper_bins(path):
    gt = ek.GT("val"); cache = json.load(open(path)); _, rr = ek.run_pipeline(cache, gt, tau=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        C = COCOeval(gt.coco, gt.coco.loadRes(rr), "segm")
        C.params.areaRng = [[0, 1e10], [0, 128 ** 2], [128 ** 2, 256 ** 2], [256 ** 2, 1e10]]; C.params.areaRngLbl = ["all", "small", "medium", "large"]
        C.evaluate(); C.accumulate(); C.summarize()
    s = C.stats * 100; R = dict(AP=s[0], S=s[3], M=s[4], L=s[5]); p = C.eval["precision"]
    for i, cid in enumerate(C.params.catIds):
        q = p[:, :, i, 0, -1]; q = q[q > -1]; R[gt.cats[cid]] = float(q.mean() * 100)
    return R


res = {}
B, A = {}, {}
for s, (name, d) in SETS.items():
    B[s] = json.load(open(os.path.join(CACHE, name + ".json"))); A[s] = apply(name, d)
print("\n결과 (짝지은 같은 예측, 표시 문턱값 이상)")
for s in SETS:
    if s == "AI Hub val3kB":
        continue
    rows = rows_for(s, B[s], A[s])
    if s == "AI Hub val3k":
        rows.update({("B", f): v for f, v in rows_for("AI Hub val3kB", B["AI Hub val3kB"], A["AI Hub val3kB"]).items()})
        s = "AI Hub 6,000"
    res[s] = {"전체": summarize(rows, s + " 전체")}
    for g in E.GROUPS:
        sub = {f: [x for x in v if x[0] == g] for f, v in rows.items()}
        res[s][g] = summarize({f: v for f, v in sub.items() if v}, s + " " + g)
print("\nCarDD val mask AP (논문 구간)  AP · S · M · L · crack · dent · scratch")
for tag, nm in (("B1-C 전 (지금 웹)", "cache_val_ens_S4s4b_m1b"), ("B1-C 후", "cache_val_ens_S4s4b_m1b_b1c")):
    R = paper_bins(os.path.join(CACHE, nm + ".json")); res.setdefault("CarDD_maskAP", {})[tag] = R
    print("  %-18s %.1f · %.1f · %.1f · %.1f · %.1f · %.1f · %.1f" % (tag, R["AP"], R["S"], R["M"], R["L"], R["crack"], R["dent"], R["scratch"]))
json.dump(res, open(os.path.join(RESULTS_EXP, "b1c_s4_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
