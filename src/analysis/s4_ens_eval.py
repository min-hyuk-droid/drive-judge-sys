# -*- coding: utf-8 -*-
"""S4 앙상블 평가 — 사전등록 docs/analysis/S4앙상블_사전등록.txt (1024 없이 S4 + s4b 2개)

1) s4b 예측 캐시 만들기 (val3k · val3kB · CarDD val, 신뢰도 0.05, 640)
2) S4 + s4b 를 run_photo.ensemble 로 합침 (같은 유형 · 박스 IoU ≥ 0.55, 신뢰도 = 합 / 2, 마스크는 가장 높은 것)
3) AI Hub 6,000장 AP (S4 대비 짝지은 2σ) · 시드 노이즈 |S4 − s4b|
   val3kB 찾기 / 오경보 (문턱값 = val3k 에서 R0-a 0.25 와 오경보 장 수를 맞춤)
   CarDD val 찾기 / 오경보 (같은 문턱값) · CarDD val mask AP (논문 구간, 신뢰도 0.05 캐시)
검사 절반은 안 씀. 출력 results/experiments/s4_ens_eval.json
사용  python -E -s src/analysis/s4_ens_eval.py
"""
import contextlib, io, json, os, sys, time
import numpy as np
from pycocotools.cocoeval import COCOeval

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "experiments"), os.path.join(HERE, "..", "decision")):
    sys.path.insert(0, p)
from paths import CACHE, DATA, IMAGES, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402
import evalkit as ek  # noqa: E402
import run_photo as rp  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
E.TAU = 0.05
W0, W4, W4B = "cardd_v8s_640_s42", "cardd_s4_last", "cardd_s4b_last"
FULL = os.path.join(DATA, "aihub_full")
gtv = ek.GT("val")
val_paths = [os.path.join(IMAGES["val"], f) for f in gtv.files]


def paths_of(sub):
    D = os.path.join(FULL, sub, "images")
    return sorted(os.path.join(D, f) for f in os.listdir(D))


FILES = {"A": "cache_aihubval3k_%s.json", "B": "cache_aihubval3kB_%s.json", "C": "cache_val_single_%s.json"}
PATHS = {"A": paths_of("val3k"), "B": paths_of("val3kB"), "C": val_paths}

# 1) s4b 캐시
t0 = time.time()
for k in "ABC":
    P.predict(W4B, PATHS[k], os.path.join(CACHE, FILES[k] % W4B))
print("s4b 예측 끝 (%.0f초)" % (time.time() - t0), flush=True)

# 2) 합치기
raw, ens = {}, {}
for k in "ABC":
    raw[k] = {w: json.load(open(os.path.join(CACHE, FILES[k] % w), encoding="utf-8")) for w in (W0, W4, W4B)}
    a, b = raw[k][W4], raw[k][W4B]
    ens[k] = {fn: [p for p in rp.ensemble([a.get(fn, []), b.get(fn, [])]) if p[1] >= 0.05] for fn in a}
ENS_C = os.path.join(CACHE, "cache_val_single_ens_s4_s4b.json")
json.dump(ens["C"], open(ENS_C, "w", encoding="utf-8"))


def imgs(k, cache):
    if k == "C":
        return P.cardd_imgs(cache)
    E.LBL = os.path.join(FULL, "val3k" if k == "A" else "val3kB", "labels")
    return E.load_aihub(cache)


NAMES = {"R0-a": W0, "S4": W4, "s4b": W4B}
T = {k: {n: K.tables(imgs(k, raw[k][w])) for n, w in NAMES.items()} for k in "ABC"}
for k in "ABC":
    T[k]["S4+s4b"] = K.tables(imgs(k, ens[k]))
MODELS = ["R0-a", "S4", "s4b", "S4+s4b"]
rec = lambda y, s, t: 100 * float((s[y == 1] >= t).mean())
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())


def match(y, s, s0):
    n = int(((s0 >= 0.25) & (y == 0)).sum()); neg = np.sort(s[y == 0])[::-1]
    return float(max(neg[n], 0.05)) if n < len(neg) else 0.05


rng = np.random.default_rng(0)
B6 = [rng.integers(0, 6000, 6000) for _ in range(500)]
BB = [rng.integers(0, 3000, 3000) for _ in range(500)]
BC = [rng.integers(0, 810, 810) for _ in range(500)]
res = dict(AIHub={}, CarDD_maskAP={})
print("\n묶음     모델     문턱값 | AP 6,000 (S4 대비 ±2σ) | val3kB 찾기 / 오경보 (S4 대비 찾기 ±2σ) | CarDD val 찾기 / 오경보 (S4 대비 오경보 ±2σ)")
for g in E.GROUPS:
    Y = {k: T[k]["S4"][0][g] for k in "ABC"}
    Y6 = np.r_[Y["A"], Y["B"]]
    S = {n: {k: T[k][n][1][g] for k in "ABC"} for n in MODELS}
    TH = {n: (0.25 if n == "R0-a" else match(Y["A"], S[n]["A"], S["R0-a"]["A"])) for n in MODELS}
    S6 = {n: np.r_[S[n]["A"], S[n]["B"]] for n in MODELS}
    res["AIHub"][g] = {}
    for n in MODELS:
        t, t4 = TH[n], TH["S4"]
        ap = K.ap(Y6, S6[n])
        dap = 2 * np.std([K.ap(Y6[i], S6[n][i]) - K.ap(Y6[i], S6["S4"][i]) for i in B6]) if n != "S4" else 0.0
        dB = 2 * np.std([rec(Y["B"][i], S[n]["B"][i], t) - rec(Y["B"][i], S["S4"]["B"][i], t4) for i in BB]) if n != "S4" else 0.0
        dC = 2 * np.std([fa(Y["C"][i], S[n]["C"][i], t) - fa(Y["C"][i], S["S4"]["C"][i], t4) for i in BC]) if n != "S4" else 0.0
        r = dict(문턱값=t, AP=ap, AP차_S4=ap - K.ap(Y6, S6["S4"]), AP2σ=dap,
                 val3kB찾기=rec(Y["B"], S[n]["B"], t), val3kB오경보=fa(Y["B"], S[n]["B"], t),
                 찾기차_S4=rec(Y["B"], S[n]["B"], t) - rec(Y["B"], S["S4"]["B"], t4), 찾기2σ=dB,
                 CarDD찾기=rec(Y["C"], S[n]["C"], t), CarDD오경보=fa(Y["C"], S[n]["C"], t),
                 CarDD오경보차_S4=fa(Y["C"], S[n]["C"], t) - fa(Y["C"], S["S4"]["C"], t4), CarDD오경보2σ=dC,
                 AP_CarDDval_사진=K.ap(Y["C"], S[n]["C"]))
        res["AIHub"][g][n] = r
        print("%-8s %-8s %.3f | %5.1f (%+5.1f ±%.1f) | %5.1f / %4.1f (%+5.1f ±%.1f) | %5.1f / %4.1f (%+5.1f ±%.1f)" % (
            g, n, t, ap, r["AP차_S4"], dap, r["val3kB찾기"], r["val3kB오경보"], r["찾기차_S4"], dB,
            r["CarDD찾기"], r["CarDD오경보"], r["CarDD오경보차_S4"], dC), flush=True)
    res["AIHub"][g]["시드노이즈_AP"] = abs(K.ap(Y6, S6["S4"]) - K.ap(Y6, S6["s4b"]))
print("\n시드 노이즈 AP |S4 − s4b|: " + " · ".join("%s %.1f" % (g, res["AIHub"][g]["시드노이즈_AP"]) for g in E.GROUPS))


def coco_paper_bins(path, gt):
    cache = json.load(open(path, encoding="utf-8"))
    _, rr = ek.run_pipeline(cache, gt, tau=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        C = COCOeval(gt.coco, gt.coco.loadRes(rr), "segm")
        C.params.areaRng = [[0, 1e10], [0, 128 ** 2], [128 ** 2, 256 ** 2], [256 ** 2, 1e10]]
        C.params.areaRngLbl = ["all", "small", "medium", "large"]
        C.evaluate(); C.accumulate(); C.summarize()
    s = C.stats * 100
    R = dict(AP=s[0], S=s[3], M=s[4], L=s[5])
    prec = C.eval["precision"]
    for i, cid in enumerate(C.params.catIds):
        pp = prec[:, :, i, 0, -1]; pp = pp[pp > -1]
        R[gt.cats[cid]] = float(pp.mean() * 100)
    return R


print("\nCarDD val mask AP (논문 구간, 신뢰도 0.05 캐시)   AP · S · M · L · crack")
for n, pth in (("R0-a", FILES["C"] % W0), ("S4", FILES["C"] % W4), ("s4b", FILES["C"] % W4B), ("S4+s4b", os.path.basename(ENS_C))):
    R = coco_paper_bins(os.path.join(CACHE, pth), gtv)
    res["CarDD_maskAP"][n] = R
    print("  %-8s %5.1f · %5.1f · %5.1f · %5.1f · %5.1f" % (n, R["AP"], R["S"], R["M"], R["L"], R["crack"]), flush=True)

# 추론 시간 (CarDD val 20장, CPU, 640) — 단일 vs 2개
from ultralytics import YOLO  # noqa: E402
ms = [YOLO(os.path.join(rp.MODELS, w + ".pt")) for w in (W4, W4B)]
ims = [rp.imread(p) for p in val_paths[:20]]
for m in ms:
    m.predict(ims[0], imgsz=640, conf=0.05, verbose=False, device="cpu")
t0 = time.time()
for im in ims:
    ms[0].predict(im, imgsz=640, conf=0.05, verbose=False, device="cpu")
t1 = (time.time() - t0) / len(ims)
t0 = time.time()
for im in ims:
    for m in ms:
        m.predict(im, imgsz=640, conf=0.05, verbose=False, device="cpu")
t2 = (time.time() - t0) / len(ims)
res["추론시간_초"] = dict(단일=t1, 둘=t2)
print("\n추론 시간 (CPU, 사진 1장, 검출만): S4 %.2f초 · S4+s4b %.2f초" % (t1, t2))
json.dump(res, open(os.path.join(RESULTS_EXP, "s4_ens_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
