# -*- coding: utf-8 -*-
"""두 장 사진(전체 + 근접) 으로 부품 대비 손상 비율을 잴 수 있는가 — CarDD 로 흉내 낸 시험
사전 등록: docs/analysis/면적산출_탐색공간_두장사진_사전등록.txt

사용: python src/decision/two_photo_sim.py [부품 가중치=parts_v8s_640_s42]
출력: results/experiments/two_photo_sim_<가중치>.txt · 예시 그림 results/figures/two_photo_<가중치>/ (로컬 전용)
"""
import os, sys, collections
import numpy as np, cv2
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402

PW = sys.argv[1] if len(sys.argv) > 1 else "parts_v8s_640_s42"
TARGET = ("dent", "scratch")
SCALES = [1.0, 1 / 2, 1 / 3]
TAU_AREA, LONG = 0.35, 1000
part_m = YOLO(os.path.join(MODELS, PW + ".pt"))
det = YOLO(os.path.join(MODELS, "cardd_v8s_640_s42.pt"))
DNAME = {i: n.replace("_", " ").strip().lower() for i, n in det.names.items()}
sift = cv2.SIFT_create()
rng = np.random.default_rng(0)
FIG = os.path.join(FIGURES, "two_photo_" + PW); os.makedirs(FIG, exist_ok=True)


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def masks(model, img, conf, names=None):
    h, w = img.shape[:2]
    r = model.predict(img, imgsz=640, conf=conf, verbose=False, device="cpu", retina_masks=True)[0]
    out = []
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            out.append(((names or model.names)[c], m))
    return out


def touches(m):
    return m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any()


def ratio(dmg, part):
    return float(np.logical_and(dmg, part).sum()) / part.sum()


def make_closeup(img, box):
    """손상 둘레를 잘라 키우고 원근 · 밝기 · 압축을 흔든 '근접 사진'. 반환: 근접, 원본→근접 변환."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(3 * max(x1 - x0, y1 - y0), 0.35 * min(W, H))
    a, b = max(0, cx - side / 2), max(0, cy - side / 2)
    c, d = min(W - 1, cx + side / 2), min(H - 1, cy + side / 2)
    cw, ch = c - a, d - b
    src = np.float32([[a, b], [c, b], [c, d], [a, d]])
    src += rng.uniform(-0.06, 0.06, (4, 2)).astype(np.float32) * np.float32([cw, ch])
    src[:, 0] = np.clip(src[:, 0], 0, W - 1); src[:, 1] = np.clip(src[:, 1], 0, H - 1)
    k = LONG / max(cw, ch); ow, oh = int(round(cw * k)), int(round(ch * k))
    dst = np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]])
    Ht = cv2.getPerspectiveTransform(src, dst)
    close = cv2.warpPerspective(img, Ht, (ow, oh), flags=cv2.INTER_LINEAR)
    close = np.clip(close.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
    close = cv2.imdecode(cv2.imencode(".jpg", close, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)
    return close, Ht


def register(close, wide):
    """근접 → 전체 호모그래피 (SIFT + 비율 검사 + RANSAC). 실패하면 None."""
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(close, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(wide, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        return None, len(good)
    p1 = np.float32([k1[m.queryIdx].pt for m in good]); p2 = np.float32([k2[m.trainIdx].pt for m in good])
    Hm, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)
    n_in = int(inl.sum()) if inl is not None else 0
    return (Hm if n_in >= 10 else None), n_in


rows = []   # 단위 = (사진, 부품, 유형)
n_img = wheel_ok = 0
for split in ("val", "test"):
    gt = ek.GT(split)
    for k, fn in enumerate(gt.files):
        im = gt.imgs[fn]; H, W = im["height"], im["width"]
        anns = [a for a in gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]])) if gt.cats[a["category_id"]] in TARGET]
        if not anns:
            continue
        img = imread(os.path.join(IMAGES[split], fn))
        parts = masks(part_m, img, 0.25)
        if split == "val":   # 시험 2: 바퀴가 잘리지 않고 함께 찍혔나
            n_img += 1; wheel_ok += any(nm == "wheel" and not touches(m) for nm, m in parts)
        units = {}
        for a in anns:
            d = gt.coco.annToMask(a).astype(bool); c = gt.cats[a["category_id"]]
            cov = [(np.logical_and(d, m).sum() / d.sum(), i) for i, (nm, m) in enumerate(parts)]
            if not cov: continue
            best, i = max(cov)
            if best >= 0.5 and not touches(parts[i][1]):
                units.setdefault((i, c), []).append(d)
        dets_full = None
        for (i, c), ds in units.items():
            pname, part = parts[i]
            g = np.logical_or.reduce(ds) & part
            ys, xs = np.nonzero(g)
            close, Ht = make_closeup(img, (xs.min(), ys.min(), xs.max(), ys.max()))
            dc = [m for nm, m in masks(det, close, TAU_AREA, DNAME) if nm == c]
            dmg_close = np.logical_or.reduce(dc) if dc else np.zeros(close.shape[:2], bool)
            r = {"fn": fn, "part": pname, "cls": c, "A1": dmg_close.mean() * 100}
            cw, ch = close.shape[1], close.shape[0]
            corners = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]).reshape(-1, 1, 2)
            true_orig = cv2.perspectiveTransform(corners, np.linalg.inv(Ht))
            for s in SCALES:
                ws, hs = int(round(W * s)), int(round(H * s))
                wide = cv2.resize(img, (ws, hs), interpolation=cv2.INTER_AREA)
                part_s = cv2.resize(part.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST).astype(bool)
                g_s = cv2.resize(np.logical_or.reduce(ds).astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST).astype(bool)
                r0 = ratio(g_s, part_s)
                S = np.float64([[s, 0, 0], [0, s, 0], [0, 0, 1]])
                Hs_true = S @ np.linalg.inv(Ht)      # 근접 → 전체(배율 s) 참 변환
                Hest, n_in = register(close, wide)
                ok = False
                if Hest is not None:
                    est = cv2.perspectiveTransform(corners, Hest); tru = true_orig * s
                    diag = np.hypot(*(tru[2, 0] - tru[0, 0]))
                    ok = np.abs(est - tru).reshape(4, 2).max() / max(diag, 1e-6) < 0.05
                warp = lambda Hm: cv2.warpPerspective(dmg_close.astype(np.uint8), Hm, (ws, hs), flags=cv2.INTER_NEAREST).astype(bool)
                a3 = ratio(warp(Hest), part_s) if ok else None
                a3_oracle = ratio(warp(Hs_true), part_s)          # 정합이 완벽할 때 (검출 오차만 남음)
                dw = [m for nm, m in masks(det, wide, TAU_AREA, DNAME) if nm == c]
                a4 = ratio(np.logical_or.reduce(dw), part_s) if dw else 0.0
                r[s] = dict(r0=r0, ok=ok, n_in=n_in, A3=a3, A3o=a3_oracle, A4=a4)
                if s == 1.0 and len(rows) < 12:
                    v = wide.copy(); v[part_s] = (0.6 * v[part_s] + 0.4 * np.array([255, 160, 0])).astype(np.uint8)
                    cs, _ = cv2.findContours(g_s.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(v, cs, -1, (0, 0, 255), 2)
                    if ok:
                        cs, _ = cv2.findContours(warp(Hest).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(v, cs, -1, (0, 255, 0), 2)
                        cv2.polylines(v, [np.int32(cv2.perspectiveTransform(corners, Hest))], True, (255, 255, 0), 2)
                    cl = close.copy()
                    cs, _ = cv2.findContours(dmg_close.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(cl, cs, -1, (0, 255, 0), 3)
                    cl = cv2.resize(cl, (int(cl.shape[1] * v.shape[0] / cl.shape[0]), v.shape[0]))
                    cv2.imencode(".jpg", np.hstack([v, cl]))[1].tofile(os.path.join(FIG, "%s_%s_%s.jpg" % (fn[:-4], pname, c)))
            rows.append(r)
        if k % 100 == 0:
            print("  %s %d/%d  단위 %d" % (split, k, len(gt.files), len(rows)), flush=True)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def boot(fn_stat, n=300):
    idx = np.arange(len(rows)); vals = []
    bs = np.random.default_rng(1)
    for _ in range(n):
        vals.append(fn_stat(bs.choice(idx, len(idx))))
    return np.percentile(vals, [2.5, 97.5])


R0 = np.array([r[1.0]["r0"] for r in rows])
T1, T2 = np.percentile(R0, [100 / 3, 200 / 3])
grade = lambda x: 0 if x < T1 else (2 if x > T2 else 1)
L = ["두 장 사진 시험 · 부품 %s · 단위(사진·부품·유형) %d개 (val+test)" % (PW, len(rows)),
     "임시 등급선 (기준 비율 3분위): %.2f%% / %.2f%%" % (T1 * 100, T2 * 100), ""]


def summarize(key, s, label):
    def stat(ix):
        rel, agree, valid = [], [], 0
        for j in ix:
            v = rows[j][s]; x = v[key]; r0 = v["r0"]
            if x is None:
                rel.append(1.0); agree.append(0); continue
            valid += 1; rel.append(abs(x - r0) / r0); agree.append(grade(x) == grade(r0))
        return np.median(rel), np.mean(agree) * 100, valid / len(ix) * 100
    m, a, v = stat(range(len(rows)))
    lo_m, hi_m = boot(lambda ix: stat(ix)[0]); lo_a, hi_a = boot(lambda ix: stat(ix)[1])
    xs = [rows[j][s][key] for j in range(len(rows))]
    ok = [j for j, x in enumerate(xs) if x is not None]
    rho = spearman([xs[j] for j in ok], [rows[j][s]["r0"] for j in ok]) if len(ok) > 3 else float("nan")
    L.append("  %-28s 값 나옴 %5.1f%% · 상대오차 중앙값 %5.1f%% [%.1f~%.1f] · 3등급 일치 %5.1f%% [%.1f~%.1f] · 순위상관 %.2f"
             % (label, v, m * 100, lo_m * 100, hi_m * 100, a, lo_a, hi_a, rho))


for s in SCALES:
    oks = [r[s]["ok"] for r in rows]
    L.append("[전체 사진 배율 %.2f]  정합 성공률 %.1f%%  (인라이어 중앙값 %d)"
             % (s, np.mean(oks) * 100, int(np.median([r[s]["n_in"] for r in rows]))))
    summarize("A3", s, "A3 두 장 (정합 실패=값 없음)")
    summarize("A3o", s, "A3 정합 완벽 가정")
    summarize("A4", s, "A4 전체 사진 한 장에서 검출")
    L.append("")
L.append("A1 근접 사진 대비 %% — 기준 비율과 순위상관 %.2f (단위가 달라 상관만)" % spearman([r["A1"] for r in rows], R0))
L.append("시험 2 바퀴: val dent·scratch 사진 %d장 중 바퀴가 잘리지 않고 찍힌 사진 %d장 (%.1f%%)" % (n_img, wheel_ok, wheel_ok / n_img * 100))
L.append("부품 분포: " + ", ".join("%s %d" % kv for kv in collections.Counter(r["part"] for r in rows).most_common()))
txt = "\n".join(L); print(txt)
open(os.path.join(RESULTS_EXP, "two_photo_sim_%s.txt" % PW), "w", encoding="utf-8").write(txt)
