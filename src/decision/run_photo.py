# -*- coding: utf-8 -*-
"""새 사진 한 장 → 최종 검출기 → decide() 판정. 웹과 실사진 확인이 같이 쓴다.

최종 검출기 (2026-11-07 교체) = S4 단일 모델 (CarDD + AI Hub 157,547장, YOLOv8s 640). 검사 절반 판정 합격.
  예전 E2 앙상블 + M1-b 는 run_photo_백업_1107_E2.py. M1-b(작은 마스크 다시 그리기)는 R0-a 마스크로 학습한 것이라
  11/8 S4 위에서 다시 확인 (CarDD val 작은 마스크 IoU XS +7.2 · S +1.3, 2σ 넘음) → 켬. 문턱값은 decide.py 의 S4 값.
--- 아래는 예전 설명 (E2 시절) ---

E2 = R0-a(640) + R0-b(640, seed 7) + R1(1024) 예측을 ensemble.py 와 같은 규칙으로 합침
     (같은 유형 · 박스 IoU >= 0.55 면 한 묶음, 신뢰도 = 합 / 3, 마스크는 묶음에서 가장 높은 것)
M1-b = 마스크 면적 128² 미만 예측만 잘라 확대해 다시 그림 (mask_refine.py apply 와 같은 계산)
카드 = 같은 사진에서 카드를 찾아 원근 변환(px2mm)을 decide 에 넘김 (카드 합성 시험과 같은 계산: card_scale.py).
       카드 위에 그려진 손상 예측(카드 무늬 · 반사를 손상으로 본 것)은 버림.
사용  python src/decision/run_photo.py <사진> [--no-card] [--mm-per-px X] [--paint yes|no] [--out 폴더]
      --mm-per-px 는 카드 대신 눈금자 · 동전으로 직접 잰 값을 넣는 확인용 (넣으면 카드 찾기는 안 함)
"""
import json, os, sys, argparse
import numpy as np
import cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "refine"))
sys.path.insert(0, os.path.join(HERE, "..", "scale"))
from paths import *  # noqa: F401,F403,E402
from decide import decide, length_px, TH_OUT  # noqa: E402
from card_scale import card_corners, card_homography, card_width_frac  # noqa: E402

MEMBERS = [("cardd_s4_last", 640), ("cardd_s4b_last", 640)]   # 11/8 S4+s4b 앙상블 (S4앙상블_사전등록.txt). S4 단독은 run_photo_백업_1108_S4.py
REFINE = True      # 11/8 S4 위에서 다시 확인해 켬 (docs/analysis/M1b_S4_재확인_사전등록.txt)
CARD_MODEL = "card_v8n_seg"
IOU = 0.55
CARD_OVERLAP = 0.5      # 예측 마스크의 이 비율 이상이 카드 위면 카드를 손상으로 본 것
_models, _refiner = {}, None


def imread(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im


def member_preds(img):
    from ultralytics import YOLO
    out = []
    for name, sz in MEMBERS:
        if name not in _models:
            _models[name] = YOLO(os.path.join(MODELS, name + ".pt"))
        m = _models[name]
        names = {i: n.replace("_", " ").strip().lower() for i, n in m.names.items()}
        r = m.predict(img, imgsz=sz, conf=0.01, iou=0.7, max_det=100, verbose=False, device="cpu")[0]
        items = []
        if r.boxes is not None and len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
            polys = r.masks.xy if r.masks is not None else [None] * len(xy)
            for k in range(len(xy)):
                pg = polys[k]
                flat = [float(v) for v in pg.reshape(-1)] if pg is not None and len(pg) >= 3 else []
                items.append([names[cl[k]], float(cf[k]), [float(v) for v in xy[k]], flat])
        out.append(items)
    return out


def box_iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - it
    return it / u if u > 0 else 0.


def ensemble(members):
    allp = sorted([p for c in members for p in c], key=lambda z: -z[1])
    groups = []
    for p in allp:
        for g in groups:
            if g[0][0] == p[0] and box_iou(g[0][2], p[2]) >= IOU:
                g[1] += p[1]; break
        else:
            groups.append([p, p[1]])
    return sorted([[g[0][0], min(1.0, g[1] / len(members)), g[0][2], g[0][3]] for g in groups], key=lambda z: -z[1])[:100]


def refine_small(img, preds):
    """mask_refine.apply 와 같은 계산 (M1-b, 가장 큰 조각만)."""
    global _refiner
    import torch
    import mask_refine as mr
    if _refiner is None:
        _refiner = mr.make_model(pretrained=False); _refiner.load_state_dict(torch.load(os.path.join(MODELS, "refine_m1b.pt"), map_location="cpu")); _refiner.eval()
    H, W = img.shape[:2]; new = []
    for cls, conf, box, poly in preds:
        if len(poly) < 6:
            new.append([cls, conf, box, poly]); continue
        pts = np.array(poly, np.float32).reshape(-1, 2)
        if cv2.contourArea(pts) >= mr.SMALL:
            new.append([cls, conf, box, poly]); continue
        mk = np.zeros((H, W), np.uint8); cv2.fillPoly(mk, [pts.round().astype(np.int32)], 1)
        ys, xs = np.nonzero(mk)
        if len(xs) == 0:
            new.append([cls, conf, box, poly]); continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        side = max(x1 - x0, y1 - y0, 8) * mr.CTX_IN; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rgb = mr.square_crop(img, cx, cy, side, mr.IN, cv2.INTER_LINEAR)
        pr = mr.square_crop(mk.astype(np.float32), cx, cy, side, mr.IN, cv2.INTER_LINEAR)
        t_im, t_pr, _, t_oh = mr.to_tensor([(rgb, pr, pr, mr.ORDER.index(cls))])
        with torch.no_grad():
            prob = torch.sigmoid(_refiner(t_im, t_pr, t_oh))[0, 0].numpy()
        s = mr.IN / side
        M = np.array([[s, 0, mr.IN / 2 - cx * s], [0, s, mr.IN / 2 - cy * s]], np.float32)
        back = cv2.warpAffine(prob, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cs, _ = cv2.findContours((back > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cs = [c.reshape(-1, 2).astype(np.float32) for c in cs if len(c) >= 3]
        if not cs:
            new.append([cls, conf, box, poly]); continue
        c = max(cs, key=cv2.contourArea)
        new.append([cls, conf, [float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())],
                    [float(v) for v in c.reshape(-1)]])
    return new


def to_decide_preds(img, preds):   # 유형별 표시 문턱값(decide.TH_OUT) 미만은 버림
    H, W = img.shape[:2]; out = []
    for cls, conf, box, poly in preds:
        if conf < TH_OUT.get(cls, 0.25) or len(poly) < 6:
            continue
        mk = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mk, [np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
        if mk.any():
            out.append({"cls": cls, "conf": conf, "mask": mu.encode(np.asfortranarray(mk))})
    return out


def dedup_dp(dp, frac=0.5):
    """11/23 같은 손상 중복 제거: 같은 유형 마스크끼리 작은 쪽의 frac 이상이 겹치면 확신 높은 것 하나만 남김.
    앙상블은 상자 IoU 0.55 로만 묶어서, 한쪽 마스크가 다른 쪽을 거의 덮는데도 상자 모양이 달라 두 개로 남는 경우가 있었음.
    정답 300장에서 검출 1,115개 중 306개가 이 중복 · 판정은 사진만 · 운전자 답 두 조건 모두 0장 바뀜 (화면 표시 · 개수만 바뀜).
    frac 0.5 는 미리 정한 값 (바꿔 보지 않음)."""
    order = sorted(range(len(dp)), key=lambda i: -dp[i]["conf"])
    keep, masks = [], {}
    for i in order:
        mi = mu.decode(dp[i]["mask"]).astype(bool); ai = int(mi.sum())
        dup = False
        for k in keep:
            if dp[k]["cls"] != dp[i]["cls"]:
                continue
            inter = int((mi & masks[k]).sum())
            if ai and inter / min(ai, int(masks[k].sum())) >= frac:
                dup = True; break
        if not dup:
            keep.append(i); masks[i] = mi
    return [dp[i] for i in sorted(keep)]


def find_card(img):
    """카드 모서리 → (px2mm 호모그래피, 카드 폭 / 사진 폭, 모서리). 못 찾으면 (None, None, None)."""
    from ultralytics import YOLO
    if CARD_MODEL not in _models:
        _models[CARD_MODEL] = YOLO(os.path.join(MODELS, CARD_MODEL + ".pt"))
    q = card_corners(_models[CARD_MODEL], img)
    if q is None:
        return None, None, None
    _, px2mm = card_homography(q)
    return px2mm, card_width_frac(q, img.shape[1]), q


def drop_on_card(img, dp, corners):
    cm = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(cm, [np.asarray(corners).round().astype(np.int32)], 1)
    keep = []
    for p in dp:
        m = mu.decode(p["mask"])
        if (m & cm).sum() < CARD_OVERLAP * m.sum():
            keep.append(p)
    return keep


def run(path, mm_per_px=None, paint=None, card=True):
    img = imread(path)
    preds = ensemble(member_preds(img))
    if REFINE:
        preds = refine_small(img, preds)
    dp = to_decide_preds(img, preds)
    px2mm = frac = corners = None
    if card and mm_per_px is None:
        px2mm, frac, corners = find_card(img)
        if corners is not None:
            dp = drop_on_card(img, dp, corners)
    res = decide(dp, img.shape[1], img.shape[0], mm_per_px=mm_per_px, paint_exposed=paint,
                 card_width_frac=frac, px2mm=px2mm)
    res["card"] = None if corners is None else {"corners": np.round(corners, 1).tolist(), "width_frac": round(frac, 3)}
    return img, dp, res


def draw(img, dp):
    ov = img.copy()
    col = {"dent": (0, 0, 255), "scratch": (0, 200, 255), "crack": (255, 0, 255), "glass shatter": (255, 200, 0),
           "lamp broken": (0, 255, 0), "tire flat": (200, 200, 200)}
    for p in dp:
        m = mu.decode(p["mask"]).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, col.get(p["cls"], (255, 255, 255)), 2)
        x, y, _, _ = cv2.boundingRect(np.vstack(cs))
        cv2.putText(ov, "%s %.2f" % (p["cls"], p["conf"]), (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    col.get(p["cls"], (255, 255, 255)), 2)
    return ov


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("--mm-per-px", type=float); ap.add_argument("--no-card", action="store_true")
    ap.add_argument("--paint", choices=["yes", "no"]); ap.add_argument("--out")
    a = ap.parse_args()
    paint = None if a.paint is None else a.paint == "yes"
    img, dp, res = run(a.photo, a.mm_per_px, paint, card=not a.no_card)
    for p in dp:
        p["length_px"] = round(length_px(p["mask"]), 1)
    print(json.dumps({"preds": [{k: v for k, v in p.items() if k != "mask"} for p in dp], "decision": res["decision"],
                      "by_type": res["by_type"], "asks": res["asks"], "card": res["card"], "size_basis": res["size_basis"]},
                     ensure_ascii=False, indent=1, default=float))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        cv2.imencode(".jpg", draw(img, dp))[1].tofile(os.path.join(a.out, os.path.splitext(os.path.basename(a.photo))[0] + "_pred.jpg"))
