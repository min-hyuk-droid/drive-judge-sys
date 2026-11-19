# -*- coding: utf-8 -*-
"""M2 — 작은 손상 검증 모듈 (YOLO 의 작은 예측을 확대해서 '진짜 손상인가' 를 다시 판단, 신뢰도를 고쳐 매김).

사전 등록: docs/analysis/검증모듈_M2_사전등록.txt
  새 신뢰도 conf' = √(conf × p),  p = 검증기가 본 진짜 손상 확률. 작은 예측(마스크 면적 < 128²)만.

사용
    python src/refine/verify.py build [<train 캐시>]     학습용 창 추출 → data/refine/ver_*.npy
    python src/refine/verify.py train [--epochs N]       학습 → models/verify_m2.pt
    python src/refine/verify.py apply <캐시 이름>          새 신뢰도로 바꾼 캐시 → <캐시 이름>_m2.json
"""
import json, os, sys, time, math
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mask_refine as R            # imread · square_crop · 경로 · 상수 재사용
from mask_refine import ROOT, IMG_DIR, ANN_DIR, OUT_DIR, ORDER, WIN, CTX_WIN, CTX_IN, IN, SMALL, CACHE

TAG = "m2"                 # m2: 기본 · m2cl: 커리큘럼 (--tag m2cl)
WEIGHTS = os.path.join(ROOT, "models", "verify_m2.pt")
CURRICULUM = False
# M2-CL 일정 (8 에폭): 난이도별 반복 횟수 (쉬움, 중간, 어려움). 표본마다 총 노출 8회로 M2 와 같음
#   쉬움 = 신뢰도>=0.25 · 면적>=64²  /  어려움 = 신뢰도<0.25 · 면적<64²  /  나머지 중간
CL_SCHED = [(1, 1, 0), (1, 1, 0), (1, 1, 1), (1, 1, 1), (1, 1, 1.5), (1, 1, 1.5), (1, 1, 1.5), (1, 1, 1.5)]
# M2-AC (어려운 것부터): M2-CL 을 뒤집은 일정. 1~2 에폭 쉬움 제외, 쉬움은 뒤에서 1.5배. 총 노출 8회 같음
AC_SCHED = [(0, 1, 1), (0, 1, 1), (1, 1, 1), (1, 1, 1), (1.5, 1, 1), (1.5, 1, 1), (1.5, 1, 1), (1.5, 1, 1)]


def poly_mask(poly, W, H):
    mk = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mk, [np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    return mk


# ── 1. 학습용 창 ───────────────────────────────────────────
def build(cache_name="cache_train_640_cardd_v8s_640_s42"):
    from pycocotools.coco import COCO
    from pycocotools import mask as mu
    coco = COCO(os.path.join(ANN_DIR, "instances_train2017.json"))
    cats = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
    ids = sorted(coco.getImgIds())
    rng = np.random.default_rng(0)
    hold = set(rng.choice(ids, size=len(ids) // 10, replace=False).tolist())      # M1 과 같은 10%
    by_file = {im["file_name"]: im for im in coco.loadImgs(ids)}
    cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
    items = []
    for fn, ps in cache.items():
        for cls, conf, box, poly in ps:
            if len(poly) >= 6 and cv2.contourArea(np.array(poly, np.float32).reshape(-1, 2)) < SMALL:
                items.append((fn, cls, conf, poly))
    N = len(items)
    X = np.lib.format.open_memmap(os.path.join(OUT_DIR, "ver_img.npy"), "w+", np.uint8, (N, WIN, WIN, 3))
    M = np.lib.format.open_memmap(os.path.join(OUT_DIR, "ver_mask.npy"), "w+", np.uint8, (N, WIN, WIN))
    meta, cur, t0 = [], None, time.time()
    for i, (fn, cls, conf, poly) in enumerate(sorted(items, key=lambda t: t[0])):
        info = by_file[fn]; W, H = info["width"], info["height"]
        if fn != cur:
            cur = fn; im = R.imread(os.path.join(IMG_DIR, "train", fn))
            anns = coco.loadAnns(coco.getAnnIds(imgIds=[info["id"]]))
        mk = poly_mask(poly, W, H)
        ys, xs = np.nonzero(mk)
        if len(xs) == 0:
            x0 = x1 = y0 = y1 = 0
        else:
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        side = max(x1 - x0, y1 - y0, 8) * CTX_WIN
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        X[i] = R.square_crop(im, cx, cy, side, WIN, cv2.INTER_AREA if side > WIN else cv2.INTER_LINEAR)
        M[i] = (R.square_crop(mk.astype(np.float32), cx, cy, side, WIN, cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        g = [a["bbox"] for a in anns if cats[a["category_id"]] == cls]
        b = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
        lab = int(bool(g) and mu.iou([b], g, [0] * len(g))[0].max() >= 0.5)
        meta.append(dict(cls=ORDER.index(cls), conf=conf, label=lab, hold=info["id"] in hold, image_id=info["id"]))
        if i % 2000 == 0:
            print("  %d/%d (%.0f초)" % (i, N, time.time() - t0))
    X.flush(); M.flush()
    json.dump(meta, open(os.path.join(OUT_DIR, "ver_meta.json"), "w"))
    tr = [m for m in meta if not m["hold"]]
    print("저장 %d개 · 진짜 비율 %.1f%% · 체크포인트용 %d개" % (N, np.mean([m["label"] for m in meta]) * 100, N - len(tr)))


def annotate_diff(cache_name="cache_train_640_cardd_v8s_640_s42"):
    """ver_meta 에 난이도(0 쉬움 · 1 중간 · 2 어려움)를 적는다. build 와 같은 순서로 다시 읽어 맞춤."""
    meta = json.load(open(os.path.join(OUT_DIR, "ver_meta.json")))
    cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
    items = []
    for fn, ps in cache.items():
        for cls, conf, box, poly in ps:
            if len(poly) >= 6:
                a = cv2.contourArea(np.array(poly, np.float32).reshape(-1, 2))
                if a < SMALL:
                    items.append((fn, conf, a))
    items = sorted(items, key=lambda t: t[0])
    assert len(items) == len(meta) and all(abs(c - m["conf"]) < 1e-6 for (_, c, _), m in zip(items, meta)), "순서가 다름"
    for (_, conf, a), m in zip(items, meta):
        hi, big = conf >= 0.25, a >= 64 ** 2
        m["diff"] = 0 if (hi and big) else (2 if (not hi and not big) else 1)
    json.dump(meta, open(os.path.join(OUT_DIR, "ver_meta.json"), "w"))
    from collections import Counter
    print("난이도별 개수 (쉬움·중간·어려움):", [Counter(m["diff"] for m in meta)[k] for k in (0, 1, 2)])


def epoch_order(tr, meta, ep, rng):
    """이번 에폭에 쓸 표본 순서. 커리큘럼이면 CL_SCHED 대로 난이도별 반복 (소수점은 무작위로 일부 한 번 더)."""
    if not CURRICULUM:
        return rng.permutation(tr)
    rep = CL_SCHED[ep]
    idx = []
    for i in tr:
        r = rep[meta[i]["diff"]]
        n = int(r) + (1 if rng.random() < r - int(r) else 0)
        idx += [i] * n
    return rng.permutation(np.array(idx, dtype=int))


def sample(X, M, meta, i, rng, train=True):
    base = WIN * CTX_IN / CTX_WIN
    if train:
        side = base * rng.uniform(0.85, 1.2)
        cx, cy = WIN / 2 + rng.uniform(-0.1, 0.1) * side, WIN / 2 + rng.uniform(-0.1, 0.1) * side
    else:
        side, cx, cy = base, WIN / 2, WIN / 2
    im = R.square_crop(X[i], cx, cy, side, IN, cv2.INTER_LINEAR)
    pr = R.square_crop(M[i].astype(np.float32), cx, cy, side, IN, cv2.INTER_LINEAR)
    if train and rng.random() < 0.5:
        im, pr = im[:, ::-1], pr[:, ::-1]
    return np.ascontiguousarray(im), np.ascontiguousarray(pr), meta[i]["cls"], meta[i]["label"]


# ── 2. 모델 ───────────────────────────────────────────────
def make_model():
    import torch, torch.nn as nn, torchvision

    class Verifier(nn.Module):
        """입력: RGB(3) + 예측 마스크(1) + 유형 원-핫(6) → 진짜 손상 확률 (로짓)."""
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.conv1, self.bn1, self.relu, self.pool = r.conv1, r.bn1, r.relu, r.maxpool
            self.extra = nn.Conv2d(7, 64, 7, 2, 3, bias=False); nn.init.zeros_(self.extra.weight)
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            self.fc = nn.Linear(512 + 6, 1)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, rgb, mask, onehot):
            x = (rgb - self.mean) / self.std
            ex = torch.cat([mask, onehot[:, :, None, None].expand(-1, -1, *mask.shape[-2:])], 1)
            x = self.relu(self.bn1(self.conv1(x) + self.extra(ex)))
            x = self.l4(self.l3(self.l2(self.l1(self.pool(x)))))
            return self.fc(torch.cat([x.mean((2, 3)), onehot], 1))[:, 0]

    return Verifier()


def to_tensor(batch):
    import torch
    im = torch.from_numpy(np.stack([b[0] for b in batch])[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    mk = torch.from_numpy(np.stack([b[1] for b in batch]))[:, None].float()
    oh = torch.nn.functional.one_hot(torch.tensor([b[2] for b in batch]), 6).float()
    y = torch.tensor([b[3] for b in batch]).float()
    return im, mk, oh, y


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    p = y.sum(); n = len(y) - p
    return float((r[y == 1].sum() - p * (p + 1) / 2) / max(p * n, 1))


def train(epochs=8, bs=64, seed=0):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed)
    X = np.load(os.path.join(OUT_DIR, "ver_img.npy"), mmap_mode="r")
    M = np.load(os.path.join(OUT_DIR, "ver_mask.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(OUT_DIR, "ver_meta.json")))
    tr = [i for i, m in enumerate(meta) if not m["hold"]]
    ho = [i for i, m in enumerate(meta) if m["hold"]]
    pos = np.mean([meta[i]["label"] for i in tr])
    net = make_model(); net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    if CURRICULUM:
        assert all("diff" in meta[i] for i in tr), "annotate_diff 를 먼저 실행"
        orders = [epoch_order(tr, meta, e, rng) for e in range(epochs)]     # 미리 정해 두어 전체 스텝 수가 정확하도록
        steps = sum(math.ceil(len(o) / bs) for o in orders)
        print("커리큘럼 일정 (에폭별 표본 수):", [len(o) for o in orders])
    else:
        orders = None
        steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=steps, pct_start=0.1)
    best, start = -1, 0
    last = WEIGHTS.replace(".pt", "_last.pt")
    if os.path.exists(last):
        st = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]; torch.set_rng_state(st["torch_rng"]); best, start = st["best"], st["epoch"]
        print("이어서 학습: %d 에폭부터 (최고 AUC %.3f)" % (start + 1, best))
    pw = torch.tensor((1 - pos) / max(pos, 1e-3))
    print("학습 %d개 (진짜 %.1f%%) · 체크포인트용 %d개 · %d 에폭" % (len(tr), pos * 100, len(ho), epochs))
    t0 = time.time()
    for ep in range(start, epochs):
        order = orders[ep] if orders is not None else rng.permutation(tr); tot = 0
        for k in range(0, len(order), bs):
            im, mk, oh, y = to_tensor([sample(X, M, meta, i, rng) for i in order[k:k + bs]])
            loss = F.binary_cross_entropy_with_logits(net(im, mk, oh), y, pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(im)
        a, a0 = evaluate(net, X, M, meta, ho)
        print("에폭 %2d  손실 %.4f  체크포인트용 AUC: 검증기 %.3f (YOLO 신뢰도 %.3f)  %.0f초" % (
            ep + 1, tot / len(order), a, a0, time.time() - t0))
        if a > best:
            best = a; torch.save(net.state_dict(), WEIGHTS)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep + 1, best=best,
                        rng=rng.bit_generator.state, torch_rng=torch.get_rng_state()), last)
    print("저장:", WEIGHTS, "최고 AUC %.3f" % best)


def evaluate(net, X, M, meta, idx):
    import torch
    net.eval(); rng = np.random.default_rng(123); s = []
    with torch.no_grad():
        for k in range(0, len(idx), 128):
            im, mk, oh, _ = to_tensor([sample(X, M, meta, i, rng, train=False) for i in idx[k:k + 128]])
            s += torch.sigmoid(net(im, mk, oh)).tolist()
    net.train()
    y = [meta[i]["label"] for i in idx]
    return auc(y, s), auc(y, [meta[i]["conf"] for i in idx])


# ── 3. 예측 캐시에 적용 ─────────────────────────────────────
def apply(cache_name, split=None):
    import torch
    split = split or cache_name.split("_")[1]
    cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
    net = make_model(); net.load_state_dict(torch.load(WEIGHTS, map_location="cpu")); net.eval()
    out, n, t0 = {}, 0, time.time()
    for fi, (fn, preds) in enumerate(cache.items()):
        im = None; new = []
        for cls, conf, box, poly in preds:
            polys = poly if (poly and isinstance(poly[0], list)) else [poly]
            if not polys or len(polys[0]) < 6:
                new.append([cls, conf, box, poly]); continue
            if im is None:
                im = R.imread(os.path.join(IMG_DIR, split, fn)); H, W = im.shape[:2]
            mk = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mk, [np.array(q, np.float32).reshape(-1, 2).round().astype(np.int32) for q in polys if len(q) >= 6], 1)
            if mk.sum() >= SMALL or mk.sum() == 0:
                new.append([cls, conf, box, poly]); continue
            ys, xs = np.nonzero(mk)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            side = max(x1 - x0, y1 - y0, 8) * CTX_IN
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            rgb = R.square_crop(im, cx, cy, side, IN, cv2.INTER_LINEAR)
            pm = R.square_crop(mk.astype(np.float32), cx, cy, side, IN, cv2.INTER_LINEAR)
            t_im, t_mk, t_oh, _ = to_tensor([(rgb, pm, ORDER.index(cls), 0)])
            with torch.no_grad():
                p = float(torch.sigmoid(net(t_im, t_mk, t_oh))[0])
            new.append([cls, round(math.sqrt(conf * p), 4), box, poly]); n += 1
        out[fn] = new
        if fi % 100 == 0:
            print("  %d/%d · 다시 매긴 예측 %d건 (%.0f초)" % (fi, len(cache), n, time.time() - t0))
    dst = os.path.join(CACHE, cache_name + "_%s.json" % TAG)
    json.dump(out, open(dst, "w"))
    print("저장:", dst, "· 다시 매긴 예측 %d건 · %.0f초" % (n, time.time() - t0))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if "--tag" in sys.argv:
        TAG = sys.argv[sys.argv.index("--tag") + 1]
        WEIGHTS = os.path.join(ROOT, "models", "verify_%s.pt" % TAG)
        CURRICULUM = TAG.endswith("cl") or TAG.endswith("ac")
        if TAG.endswith("ac"):
            CL_SCHED = AC_SCHED
    if cmd == "diff": annotate_diff()
    if cmd == "build": build(*sys.argv[2:3])
    elif cmd == "train":
        ep = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 8
        train(epochs=ep)
    elif cmd == "apply": apply(sys.argv[2])
