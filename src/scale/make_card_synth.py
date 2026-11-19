# -*- coding: utf-8 -*-
"""카드 축척 합성 데이터 만들기 — CarDD 사진에 ID-1 카드(85.60×53.98mm)를 원근을 주어 붙인다.
사전 등록: docs/analysis/카드축척_합성시험_사전등록.txt

출력 data/card_synth/{images,labels}/{train,val,test}/  (YOLO 분할 형식, 클래스 0 = card)
     data/card_synth/meta_<split>.json  (사진별 정답: 원본 파일, 카드 모서리, 카드 mm → 화소 호모그래피)
     data/card_synth/card.yaml
사용 python src/scale/make_card_synth.py [학습 장수=2500]
"""
import os, sys, json, math, random
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
import evalkit as ek  # noqa: E402
from paths import *  # noqa: F401,F403,E402

CW, CH, CR = 85.60, 53.98, 3.18          # 카드 mm, 모서리 반지름
TPX = 10                                  # 카드 그림 해상도 (px/mm)
OUT = os.path.join(DATA, "card_synth")
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 2500


def rounded_mask(w, h, r):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1); cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    return m


def card_design(rng):
    """실제 브랜드 없는 카드 그림 (BGR, 856×540)."""
    w, h = int(CW * TPX), int(CH * TPX)
    c1, c2 = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    k = rng.random()
    if k < 0.15:   # 흰색 · 검은색 계열 (신분증 · 카드 흔한 색)
        v = rng.choice([235, 245, 30, 45]); c1 = c2 = np.array([v, v, v]) + rng.integers(-10, 10, 3)
    t = np.linspace(0, 1, w)[None, :, None] if rng.random() < 0.5 else np.linspace(0, 1, h)[:, None, None]
    img = (c1 * (1 - t) + c2 * t) * np.ones((h, w, 1))
    img = img.astype(np.float32)
    for _ in range(rng.integers(0, 4)):      # 띠 · 도형
        col = rng.integers(0, 256, 3).tolist(); a = rng.uniform(0.15, 0.5); ov = img.copy()
        if rng.random() < 0.5:
            y0 = rng.integers(0, h); cv2.rectangle(ov, (0, y0), (w, y0 + rng.integers(20, 120)), col, -1)
        else:
            cv2.circle(ov, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(60, 400)), col, -1)
        img = img * (1 - a) + ov * a
    if rng.random() < 0.8:                   # IC 칩
        x0, y0 = int(rng.uniform(70, 140)), int(rng.uniform(170, 250))
        cv2.rectangle(img, (x0, y0), (x0 + 110, y0 + 85), (60, 170, 210), -1)
        for d in (28, 56): cv2.line(img, (x0, y0 + d), (x0 + 110, y0 + d), (40, 110, 150), 3)
    img = np.clip(img, 0, 255).astype(np.uint8)
    tc = (255, 255, 255) if img.mean() < 128 else (30, 30, 30)
    for _ in range(rng.integers(1, 5)):      # 글자 모양 블록 (번호 · 이름 줄)
        x0, y0 = int(rng.uniform(40, 400)), int(rng.uniform(300, 500)); n = int(rng.integers(4, 16))
        for j in range(n):
            cv2.rectangle(img, (x0 + j * 28, y0), (x0 + j * 28 + 20, y0 + 30), tc, -1)
    if rng.random() < 0.5:
        cv2.putText(img, "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ"), int(rng.integers(3, 8)))),
                    (int(rng.uniform(40, 400)), int(rng.uniform(60, 140))), cv2.FONT_HERSHEY_SIMPLEX, 2.2, tc, 4)
    return np.clip(img, 0, 255).astype(np.uint8)


def pose_homography(rng, W, H, center, width_px):
    """3차원으로 기울인 카드의 mm → 화소 호모그래피."""
    ax, ay, az = [math.radians(v) for v in (rng.uniform(-35, 35), rng.uniform(-35, 35), rng.uniform(-180, 180))]
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    R = Rx @ Ry @ Rz; f = float(W)
    Z = f * CW / width_px                      # 카드가 대략 width_px 로 보이는 거리
    P = np.array([[-CW / 2, -CH / 2, 0], [CW / 2, -CH / 2, 0], [CW / 2, CH / 2, 0], [-CW / 2, CH / 2, 0]]) @ R.T
    P[:, 2] += Z
    img_pts = np.stack([f * P[:, 0] / P[:, 2], f * P[:, 1] / P[:, 2]], 1)
    img_pts += np.array(center) - img_pts.mean(0)
    src = np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]])
    return cv2.getPerspectiveTransform(src, np.float32(img_pts)), img_pts


def composite(img, dmask, design, rng):
    H, W = img.shape[:2]
    ys, xs = np.nonzero(dmask)
    for _ in range(40):                        # 손상 근처, 손상과 겹치지 않는 자리
        wpx = rng.uniform(0.08, 0.35) * W
        if len(xs):
            k = rng.integers(len(xs)); c = (xs[k] + rng.normal(0, 0.6 * wpx), ys[k] + rng.normal(0, 0.6 * wpx))
        else:
            c = (rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H)
        Hm, pts = pose_homography(rng, W, H, c, wpx)
        if pts[:, 0].min() < 2 or pts[:, 1].min() < 2 or pts[:, 0].max() > W - 3 or pts[:, 1].max() > H - 3:
            continue
        S = np.diag([1 / TPX, 1 / TPX, 1.0])                 # 카드 그림 화소 → mm
        Ht = Hm @ S
        alpha = cv2.warpPerspective(rounded_mask(design.shape[1], design.shape[0], int(CR * TPX)), Ht, (W, H), flags=cv2.INTER_LINEAR)
        if (alpha > 127)[dmask > 0].sum() > 0.03 * (alpha > 127).sum():
            continue
        break
    else:
        return None
    card = cv2.warpPerspective(design, Ht, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
    out = img.astype(np.float32)
    sh = cv2.GaussianBlur(np.roll(alpha, (int(rng.integers(2, 12)), int(rng.integers(2, 12))), (0, 1)), (0, 0), rng.uniform(3, 9)) / 255.0
    out *= (1 - rng.uniform(0.15, 0.45) * sh[..., None])   # 그림자
    gx = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.9, 1.25), W)[None, :, None]
    card *= gx * rng.uniform(0.7, 1.15)                      # 조명
    a = (alpha / 255.0)[..., None]
    out = out * (1 - a) + card * a
    if rng.random() < 0.2:                                   # 손가락 가림 (모서리 하나 근처)
        p = pts[rng.integers(4)]; d = (pts.mean(0) - p); d /= np.linalg.norm(d) + 1e-6
        q = p + d * rng.uniform(0.05, 0.25) * np.linalg.norm(pts[1] - pts[0])
        ax_ = (int(0.09 * np.linalg.norm(pts[1] - pts[0])), int(0.05 * np.linalg.norm(pts[1] - pts[0])))
        skin = np.array([rng.uniform(90, 140), rng.uniform(130, 180), rng.uniform(170, 230)])
        cv2.ellipse(out, (int(q[0]), int(q[1])), (max(ax_[0], 4), max(ax_[1], 3)), float(rng.uniform(0, 180)), 0, 360, skin.tolist(), -1)
    if rng.random() < 0.7:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.5))
    out += rng.normal(0, rng.uniform(0, 6), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])[1], cv2.IMREAD_COLOR)
    return out, Hm, pts, alpha


def card_polygon(Hm, n=12):
    """둥근 모서리 카드 윤곽 (mm) → 화소 다각형 (분할 라벨용)."""
    P = []
    for cx, cy, a0 in ((CW - CR, CR, -90), (CW - CR, CH - CR, 0), (CR, CH - CR, 90), (CR, CR, 180)):
        for t in np.linspace(a0, a0 + 90, n):
            P.append((cx + CR * math.cos(math.radians(t)), cy + CR * math.sin(math.radians(t))))
    return cv2.perspectiveTransform(np.float32(P).reshape(-1, 1, 2), Hm).reshape(-1, 2)


rng0 = np.random.default_rng(0)
designs = [card_design(np.random.default_rng(1000 + i)) for i in range(250)]
D_TRAIN, D_TEST = designs[:200], designs[200:]
plan = {"train": (N_TRAIN, D_TRAIN, "train"), "val": (300, D_TRAIN, "val"), "test": (10 ** 9, D_TEST, "test")}
for split, (n_want, ds, src) in plan.items():
    gt = ek.GT(src)
    files = [f for f in gt.files
             if any(gt.cats[a["category_id"]] in ("dent", "scratch") for a in gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[gt.imgs[f]["id"]])))]
    rng = np.random.default_rng({"train": 1, "val": 2, "test": 3}[split])
    if split == "test":
        order = files                                         # test 는 사진마다 한 장씩
    else:
        order = [files[i % len(files)] for i in rng.permutation(max(n_want, len(files)))[:n_want]]
    di, dl = os.path.join(OUT, "images", split), os.path.join(OUT, "labels", split)
    os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
    meta = []
    for k, fn in enumerate(order):
        im = gt.imgs[fn]
        anns = gt.coco.loadAnns(gt.coco.getAnnIds(imgIds=[im["id"]]))
        dm = np.zeros((im["height"], im["width"]), np.uint8)
        for a in anns:
            dm |= gt.coco.annToMask(a)
        img = cv2.imdecode(np.fromfile(os.path.join(IMAGES[src], fn), np.uint8), cv2.IMREAD_COLOR)
        r = composite(img, dm, ds[rng.integers(len(ds))], rng)
        if r is None:
            continue
        out, Hm, pts, _ = r
        name = "%s_%05d" % (split, k)
        cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(os.path.join(di, name + ".jpg"))
        poly = card_polygon(Hm); Hh, Ww = out.shape[:2]
        open(os.path.join(dl, name + ".txt"), "w").write(
            "0 " + " ".join("%.5f %.5f" % (x / Ww, y / Hh) for x, y in poly) + "\n")
        meta.append({"name": name, "src_split": src, "file": fn, "corners": pts.tolist(), "H_mm2px": Hm.tolist(),
                     "card_width_frac": float(np.linalg.norm(pts[1] - pts[0]) / Ww)})
        if k % 200 == 0:
            print("  %s %d/%d" % (split, k, len(order)), flush=True)
    json.dump(meta, open(os.path.join(OUT, "meta_%s.json" % split), "w"), indent=0)
    print("%s: %d장" % (split, len(meta)), flush=True)
open(os.path.join(OUT, "card.yaml"), "w").write(
    "path: %s\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: card\n" % OUT.replace("\\", "/"))
