# -*- coding: utf-8 -*-
"""카드 축척 합성 시험 평가 (test 한 번) — 사전 등록: docs/analysis/카드축척_합성시험_사전등록.txt

사용  python src/scale/eval_card_scale.py <카드 분할 가중치 이름> [split=test] [검출기=e2|s4]
      s4 = 최종 검출기 S4 마스크 (decide.py TH_AREA 유형별 문턱값), 출력 이름 끝에 _s4 (2026-11-08 추가)
출력  results/experiments/card_scale_<가중치>_<split>.txt
오차 나눠 보기
  축척만     정답 손상 마스크 · 예측 호모그래피  vs  정답 마스크 · 정답 호모그래피   (카드 검출 오차)
  마스크만   예측 손상 마스크 · 정답 호모그래피  vs  정답 마스크 · 정답 호모그래피   (손상 분할 오차)
  최종       예측 손상 마스크 · 예측 호모그래피  vs  정답 마스크 · 정답 호모그래피
"""
import os, sys, json
import numpy as np, cv2
from pycocotools import mask as mu
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402
from card_scale import card_corners, card_homography, length_mm, mm_per_px_at  # noqa: E402

WN = sys.argv[1]; SPLIT = sys.argv[2] if len(sys.argv) > 2 else "test"
DET = sys.argv[3] if len(sys.argv) > 3 else "e2"
SUF = "" if DET == "e2" else "_" + DET
model = YOLO(os.path.join(MODELS, WN + ".pt"))
SD = os.path.join(DATA, "card_synth")
meta = json.load(open(os.path.join(SD, "meta_%s.json" % SPLIT)))
src = meta[0]["src_split"]
gt = ek.GT(src)
if DET == "e2":
    cache = json.load(open(os.path.join(CACHE, "cache_%s_ens_E2_m1b.json" % src)))
    _, res = ek.run_pipeline(cache, gt, tau=0.35, need_rle=True)
else:
    sys.path.insert(0, os.path.join(HERE, "..", "decision"))
    from decide import TH_AREA  # noqa: E402
    cname = {"val": "cache_val_single_cardd_s4_last", "test": "cache_test_640_cardd_s4_last"}[src]
    cache = json.load(open(os.path.join(CACHE, cname + ".json")))
    _, res = ek.run_pipeline(cache, gt, tau=0.05, need_rle=True)
    inv = {v: k for k, v in gt.cat_id.items()}
    res = [r for r in res if r["score"] >= TH_AREA.get(inv[r["category_id"]], 0.25)]
by = {}
for r in res:
    by.setdefault(r["image_id"], []).append(r)

rows = []
for k, m in enumerate(meta):
    img = cv2.imdecode(np.fromfile(os.path.join(SD, "images", SPLIT, m["name"] + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
    Ht = np.array(m["H_mm2px"]); Ht_inv = np.linalg.inv(Ht)
    true_c = np.array(m["corners"])
    q = card_corners(model, img)
    row = {"name": m["name"], "wfrac": m["card_width_frac"], "found": q is not None}
    if q is not None:
        Hp, Hp_inv = card_homography(q)
        pc = cv2.perspectiveTransform(np.float32([[[0, 0]], [[85.6, 0]], [[85.6, 53.98]], [[0, 53.98]]]), Hp).reshape(4, 2)
        # 모서리 오차: 카드 대칭(180° 회전)을 고려해 가장 가까운 대응으로
        err = min(np.linalg.norm(np.roll(pc, s, 0) - true_c, axis=1).mean() for s in range(4))
        row["corner_err_frac"] = float(err / (np.linalg.norm(true_c[1] - true_c[0]) + 1e-9))
        # 기울기: 정답 호모그래피로 본 카드 면의 원근 정도 (짧은 변 / 긴 변 비 왜곡)
        im = gt.imgs[m["file"]]
        anns = [a for a in gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]])) if gt.cats[a["category_id"]] in ("dent", "scratch")]
        ps = by.get(im["id"], [])
        L = []
        for a in anns:
            c = gt.cats[a["category_id"]]; g = gt.coco.annToRLE(a); gm = mu.decode(g)
            ys, xs = np.nonzero(gm)
            sc_t = mm_per_px_at(Ht_inv, (xs.mean(), ys.mean())); sc_p = mm_per_px_at(Hp_inv, (xs.mean(), ys.mean()))
            ent = {"cls": c, "scale_err": sc_p / sc_t - 1, "g_true": length_mm(gm, Ht_inv), "g_predH": length_mm(gm, Hp_inv)}
            cand = [p for p in ps if gt.cats[p["category_id"]] == c]
            if cand:
                ious = mu.iou([p["segmentation"] for p in cand], [g], [0])[:, 0]; j = int(np.argmax(ious))
                if ious[j] >= 0.3:
                    pm = mu.decode(cand[j]["segmentation"])
                    ent["p_trueH"] = length_mm(pm, Ht_inv); ent["p_predH"] = length_mm(pm, Hp_inv)
            L.append(ent)
        row["dmg"] = L
    rows.append(row)
    if k % 50 == 0:
        print("  %d/%d" % (k, len(meta)), flush=True)


def q_band(r, q):
    return float(np.exp(np.percentile(np.abs(np.log(np.asarray(r))), q)) - 1)


def summ(sel, label):
    f = [r for r in sel if r["found"]]
    D = [d for r in f for d in r["dmg"]]
    sc = np.array([d["scale_err"] for d in D])
    so = np.array([d["g_predH"] / d["g_true"] for d in D if d["g_true"] > 0])
    mo = np.array([d["p_trueH"] / d["g_true"] for d in D if "p_trueH" in d and d["g_true"] > 0])
    fi = np.array([d["p_predH"] / d["g_true"] for d in D if "p_predH" in d and d["g_true"] > 0])
    ce = np.array([r["corner_err_frac"] for r in f])
    s = ["[%s] 사진 %d · 검출 %.1f%% · 모서리 오차(카드 폭 대비) 중앙값 %.2f%% · 90%% %.2f%%" %
         (label, len(sel), len(f) / max(1, len(sel)) * 100, np.median(ce) * 100, np.percentile(ce, 90) * 100)]
    if len(sc):
        s.append("    축척 오차      중앙값 %.1f%% · 90%% 분위 %.1f%%   (손상 %d개)" % (np.median(np.abs(sc)) * 100, np.percentile(np.abs(sc), 90) * 100, len(sc)))
        s.append("    길이 · 축척만   중앙값 %.1f%% · 90%% 폭 ±%.1f%%" % (np.median(np.abs(so - 1)) * 100, q_band(so, 90) * 100))
    if len(mo):
        s.append("    길이 · 마스크만 중앙값 %.1f%% · 90%% 폭 ±%.1f%%   (짝지어진 손상 %d개)" % (np.median(np.abs(mo - 1)) * 100, q_band(mo, 90) * 100, len(mo)))
        s.append("    길이 · 최종     중앙값 %.1f%% · 90%% 폭 ±%.1f%% · ±35%% 밖 %.1f%% · ±40%% 밖 %.1f%%" %
                 (np.median(np.abs(fi - 1)) * 100, q_band(fi, 90) * 100,
                  (np.abs(np.log(fi)) > np.log(1.35)).mean() * 100, (np.abs(np.log(fi)) > np.log(1.40)).mean() * 100))
        rng = np.random.default_rng(0)
        bs = [q_band(fi[rng.integers(0, len(fi), len(fi))], 90) * 100 for _ in range(500)]
        lm = np.abs(np.log(fi))
        s.append("    배율 기준 최종  중앙값 ±%.1f%% · 90%% 폭 ±%.1f%% (2σ %.1f) · ±50%% 밖 %.1f%% · 짝지은 손상 %d / 정답 %d" %
                 (q_band(fi, 50) * 100, q_band(fi, 90) * 100, 2 * np.std(bs), (lm > np.log(1.5)).mean() * 100, len(fi), len(D)))
    return s


L = ["카드 축척 합성 시험 · %s · %s · 검출기 %s (배경 CarDD %s, 처음 보는 카드 디자인 50종)" % (WN, SPLIT, DET, src)]
L += summ(rows, "전체")
L += summ([r for r in rows if r["wfrac"] >= 0.15], "카드 폭 15% 이상")
for lo, hi in ((0.08, 0.15), (0.15, 0.25), (0.25, 0.36)):
    L += summ([r for r in rows if lo <= r["wfrac"] < hi], "카드 폭 %d~%d%%" % (lo * 100, hi * 100))
txt = "\n".join(L); print(txt)
open(os.path.join(RESULTS_EXP, "card_scale_%s_%s%s.txt" % (WN, SPLIT, SUF)), "w", encoding="utf-8").write(txt)
json.dump(rows, open(os.path.join(RESULTS_EXP, "card_scale_%s_%s%s.json" % (WN, SPLIT, SUF)), "w"), default=float)
