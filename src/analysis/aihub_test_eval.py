# -*- coding: utf-8 -*-
"""검사 절반 1회 측정 — 사전등록 docs/analysis/AIHub_본학습_사전등록.txt '최종 검출기 확정 · 검사 절반 측정 계획'

  th    val3k + val3kB 6,000장(캐시)에서 S4 문턱값을 R0-a(0.25) 와 오경보 장 수를 맞춰 고정 → results/experiments/aihub_test_th.json
        검사 사진은 읽지 않음. 이 값을 사전등록 파일에 적은 뒤 test 를 돌림.
  test  위 문턱값 그대로 검사 절반(data/aihub_full/test) · CarDD val · CarDD test · 샘플 검사 400(참고) 측정 → aihub_test_eval.json
사용  python -I src/analysis/aihub_test_eval.py th|test
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA, CACHE, IMAGES, EXTERNAL, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import aihub_pilot_eval as P  # noqa: E402
import aihub_s1_ceiling as K  # noqa: E402
import evalkit as ek  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
M = {"R0-a": "cardd_v8s_640_s42", "S4": "cardd_s4_last"}
E.TAU = 0.05
FULL = os.path.join(DATA, "aihub_full")
TH_JSON = os.path.join(RESULTS_EXP, "aihub_test_th.json")


def aihub(sub_dir, lbl, files, w, tag):
    E.LBL = lbl
    ca = P.predict(w, [os.path.join(sub_dir, f) for f in files], os.path.join(CACHE, "cache_%s_%s.json" % (tag, w)))
    return E.load_aihub(ca)


def full(sub, w):
    D = os.path.join(FULL, sub)
    return aihub(os.path.join(D, "images"), os.path.join(D, "labels"), sorted(os.listdir(os.path.join(D, "images"))), w, "aihubfulltest" if sub == "test" else "aihub" + sub)  # aihubtest = 샘플 400 캐시 이름


def cardd(split, w):
    gt = ek.GT(split)
    tag = "cache_val_single_%s.json" if split == "val" else "cache_test_single_%s.json"
    ca = P.predict(w, [os.path.join(IMAGES[split], f) for f in gt.files], os.path.join(CACHE, tag % w))
    out = []
    for fn in gt.files:
        im = gt.imgs[fn]; H, W = im["height"], im["width"]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        out.append(dict(fn=fn, src="cardd", gts=[(E.GROUP.get(gt.cats[a["category_id"]], "tire"), gt.coco.annToRLE(a)) for a in anns],
                        preds=E.pred_list(ca.get(fn, []), H, W)))
    return out


if sys.argv[1] == "th":
    Y, S = {}, {}
    for k, w in M.items():
        imgs = full("val3k", w) + full("val3kB", w)
        Y, S[k] = K.tables(imgs)
    TH = {}
    for g in E.GROUPS:
        n = int(((S["R0-a"][g] >= 0.25) & (Y[g] == 0)).sum())
        neg = np.sort(S["S4"][g][Y[g] == 0])[::-1]
        t = float(max(neg[n], 0.05)) if n < len(neg) else 0.05
        TH[g] = t
        print("%-8s R0-a 오경보 %d장 / 6,000 → S4 문턱값 %.4f (그때 S4 오경보 %d장)%s" % (
            g, n, t, int(((S["S4"][g] >= t) & (Y[g] == 0)).sum()), "  ← 하한 0.05" if t == 0.05 else ""))
    json.dump(TH, open(TH_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sys.exit()

TH = {"R0-a": {g: 0.25 for g in E.GROUPS}, "S4": json.load(open(TH_JSON, encoding="utf-8"))}
print("문턱값", TH)
rec = lambda y, s, t: 100 * float((s[y == 1] >= t).mean())
fa = lambda y, s, t: 100 * float((s[y == 0] >= t).mean())
cut = lambda imgs, th: [dict(im, preds=[p for p in im["preds"] if p[1] >= th.get(E.GROUP.get(p[0]), 0.25)]) for im in imgs]
sample_lbl = os.path.join(EXTERNAL, "aihub581_sample", "라벨링데이터", "TL_damage", "damage")
SETS = {"AI Hub 검사": lambda w: full("test", w),
        "CarDD val": lambda w: cardd("val", w),
        "CarDD test": lambda w: cardd("test", w),
        "샘플 검사 400 (참고)": lambda w: aihub(P.AIHUB_IMG, sample_lbl, P.TEST, w, "aihubtest")}
res = dict(문턱값=TH, 결과={})
for name, fn in SETS.items():
    D = {k: fn(w) for k, w in M.items()}
    N = len(D["R0-a"]); assert [im["fn"] for im in D["R0-a"]] == [im["fn"] for im in D["S4"]]
    Y, S0 = K.tables(D["R0-a"]); _, S1 = K.tables(D["S4"])
    rng = np.random.default_rng(0); BS = [rng.integers(0, N, N) for _ in range(500)]
    print("\n== %s (%d장)" % (name, N))
    print("  묶음      정답장  AP R0-a   S4    차 ±2σ        | 찾기 R0-a   S4    차 ±2σ        | 오경보%% R0-a  S4   차 ±2σ")
    r = res["결과"][name] = dict(장수=N)
    for g in E.GROUPS:
        y, a, b, t = Y[g], S0[g], S1[g], TH["S4"][g]
        if not y.sum():
            continue
        ap0, ap1 = K.ap(y, a), K.ap(y, b)
        dap = 2 * np.std([K.ap(y[i], b[i]) - K.ap(y[i], a[i]) for i in BS])
        d = 2 * np.std(np.array([(rec(y[i], b[i], t) - rec(y[i], a[i], .25), fa(y[i], b[i], t) - fa(y[i], a[i], .25)) for i in BS]), axis=0)
        f0, f1, o0, o1 = rec(y, a, .25), rec(y, b, t), fa(y, a, .25), fa(y, b, t)
        print("  %-8s %5d  %5.1f  %5.1f  %+5.1f ±%3.1f   | %5.1f  %5.1f  %+5.1f ±%3.1f   | %5.1f  %5.1f  %+5.1f ±%3.1f" % (
            g, y.sum(), ap0, ap1, ap1 - ap0, dap, f0, f1, f1 - f0, d[0], o0, o1, o1 - o0, d[1]))
        r[g] = dict(정답장=int(y.sum()), AP=[ap0, ap1], AP2σ=dap, 찾기=[f0, f1], 찾기2σ=d[0], 오경보=[o0, o1], 오경보2σ=d[1])
    for k in M:
        s = E.summarize([E.per_image(im) for im in cut(D[k], TH[k])])
        print("  %-5s 정답 밖 %.2f/장 | IoU0.1 손상 찾기 " % (k, s["정답밖예측_장당"]) + " ".join("%s %.1f" % (g, s[g]["손상IoU01"]) for g in E.GROUPS if g in s))
        r[k + " 요약"] = s
    json.dump(res, open(os.path.join(RESULTS_EXP, "aihub_test_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
