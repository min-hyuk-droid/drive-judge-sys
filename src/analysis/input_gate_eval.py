# -*- coding: utf-8 -*-
"""입력 검사 시험 — 사고 차 사진이 아닌 사진(멀쩡한 차 · 차 아닌 것)을 걸러 낼 수 있는가 (11/19)
후보
  (가) 차량 확인: COCO 사전학습 YOLOv8s-seg (yolov8s-seg.pt) 로 car · motorcycle · bus · truck 최고 신뢰도를 봄
  (나) 확실한 손상 확인: 확신 문턱값(decide.TH_REVIEW)을 넘는 손상이 하나도 없으면 판정 불가
사진
  진짜 사고 사진  data/judge_gt (200) · data/judge_gt2 (100) · data/test_upload_10 (10)
  멀쩡한 차       data/ood_test/normal_car (위키미디어 공용)
  차 아닌 사진    data/ood_test/non_car    (위키미디어 공용)
사용  python -I src/analysis/input_gate_eval.py
출력  results/experiments/input_gate_eval.json
"""
import csv, json, os, pickle, sys, collections
import numpy as np
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, CACHE, RESULTS_EXP  # noqa: E402
import run_photo as rp  # noqa: E402
import judge as J  # noqa: E402
from decide import TH_REVIEW  # noqa: E402
from ultralytics import YOLO  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
coco = YOLO(os.path.join(ROOT, "yolov8s-seg.pt"))
VEH = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def vehicle_conf(img):
    r = coco.predict(img, imgsz=640, conf=0.05, verbose=False, device="cpu")[0]
    best = {v: 0.0 for v in VEH.values()}
    for c, cf in zip(r.boxes.cls.numpy().astype(int), r.boxes.conf.numpy()):
        if c in VEH:
            best[VEH[c]] = max(best[VEH[c]], float(cf))
    return best


def run_one(path, cached=None):
    img = rp.imread(path)
    if cached is None:
        preds = rp.refine_small(img, rp.ensemble(rp.member_preds(img)))
        dp = rp.to_decide_preds(img, preds); parts = J.part_preds(img); W, H = img.shape[1], img.shape[0]
    else:
        dp, W, H = cached["dp"], cached["W"], cached["H"]
        parts = [(n, cf, mu.decode(m).astype(bool)) for n, cf, m in cached["parts"]]
    res = J.judge(dp, parts, W, H)
    certain = any(p["conf"] >= TH_REVIEW.get(p["cls"], 0.6) for p in dp)
    return {"level": res["level"], "n_dmg": len(dp), "certain": certain,
            "max_conf": round(max([p["conf"] for p in dp], default=0), 3), "veh": vehicle_conf(img)}


groups = collections.OrderedDict()
for SET, csvn in (("judge_gt", "judge_gt_성민혁_2차.csv"), ("judge_gt2", "judge_gt2_성민혁_새100.csv")):
    inp = pickle.load(open(os.path.join(CACHE, "judge_inputs_%s.pkl" % SET), "rb"))
    gt = {r["id"]: r["grade"] for r in csv.DictReader(open(os.path.join(DATA, SET, csvn), encoding="utf-8-sig"))}
    for i in sorted(inp):
        groups.setdefault("사고사진", []).append(dict(id="%s/%s" % (SET, i), gt=gt[i], **run_one(os.path.join(DATA, SET, "images", i + ".jpg"), inp[i])))
for f in sorted(os.listdir(os.path.join(DATA, "test_upload_10"))):
    if f.endswith(".jpg"):
        groups["사고사진"].append(dict(id="test_upload_10/" + f, gt=None, **run_one(os.path.join(DATA, "test_upload_10", f))))
for kind, name in (("normal_car", "멀쩡한차"), ("non_car", "차아님")):
    d = os.path.join(DATA, "ood_test", kind)
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            groups.setdefault(name, []).append(dict(id="%s/%s" % (kind, f), gt=None, **run_one(os.path.join(d, f))))
    print(name, "끝", flush=True)


def summarize(rows):
    n = len(rows); lv = collections.Counter(r["level"] for r in rows)
    out = {"사진": n, "지금 판정": dict(lv)}
    for t in (0.25, 0.5):
        out["(가) 차량 없음 (최고 신뢰도 < %.2f)" % t] = sum(max(r["veh"].values()) < t for r in rows)
    out["(나) 확실한 손상 없음"] = sum(not r["certain"] for r in rows)
    out["(가+나) 차량 없음(<0.25) 이고 확실한 손상 없음"] = sum(max(r["veh"].values()) < 0.25 and not r["certain"] for r in rows)
    return out


res = {k: summarize(v) for k, v in groups.items()}
acc = groups["사고사진"]
# 진짜 사고 사진 중 걸러지는 것의 정답 분포 (정답 있는 300장)
for t in (0.25, 0.5):
    res["사고사진"]["(가) %.2f 로 거절되는 사진의 정답" % t] = dict(collections.Counter(r["gt"] for r in acc if r["gt"] and max(r["veh"].values()) < t))
res["사고사진"]["(나) 로 바뀌는 사진의 정답 · 지금 판정"] = dict(collections.Counter("%s / 지금 %s" % (r["gt"], r["level"]) for r in acc if r["gt"] and not r["certain"] and r["level"] != "판정 불가"))
res["사고사진"]["(가+나) 로 거절되는 사진의 정답 · 지금 판정"] = dict(collections.Counter("%s / 지금 %s" % (r["gt"], r["level"]) for r in acc if r["gt"] and max(r["veh"].values()) < 0.25 and not r["certain"] and r["level"] != "판정 불가"))
res["사고사진_전체"] = acc
res["상세_사고사진_아닌것"] = {k: v for k, v in groups.items() if k != "사고사진"}
json.dump(res, open(os.path.join(RESULTS_EXP, "input_gate_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("상세_사고사진_아닌것", "사고사진_전체")}, ensure_ascii=False, indent=1))
for k, rows in res["상세_사고사진_아닌것"].items():
    print("==", k)
    for r in rows:
        print("  %-26s 판정 %-5s 손상 %d개 최고 %.2f 확실 %s | 차량 %s" % (r["id"], r["level"], r["n_dmg"], r["max_conf"], r["certain"],
              {a: round(b, 2) for a, b in r["veh"].items() if b > 0}))
