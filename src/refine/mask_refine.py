# -*- coding: utf-8 -*-
"""M1 — 작은 손상 마스크 정제 모듈 (YOLO 뒤에 붙는 2단계).

왜: YOLO 마스크 격자(160)로도 XS 83.7% · S 97.7% 까지 그릴 수 있는데 실제는 66.9% · 72.3%.
    격자를 2배로 한 P2 도 효과가 없었다 → 해상도가 아니라 공용 프로토타입 32장을 섞어 마스크를 만드는
    YOLO 방식의 한계로 보고, 작은 손상만 원본에서 잘라 확대해 물체 하나씩 마스크를 다시 그린다
    (논문 DCN+ 처럼 물체마다 따로 그리는 방식). 사전 등록: docs/analysis/마스크정제모듈_사전등록.txt

사용
    python src/refine/mask_refine.py build                 학습용 창(window) 추출 → data/refine/
    python src/refine/mask_refine.py calib                 흉내 낸 대략적 마스크의 IoU 확인 (실제 YOLO 와 비슷한지)
    python src/refine/mask_refine.py train [--epochs N]    학습 → models/refine_m1.pt
    python src/refine/mask_refine.py apply <캐시 이름>      예측 캐시의 작은 마스크를 정제 → <캐시 이름>_m1.json
"""
import json, os, sys, time, math
import numpy as np
import cv2
from pycocotools.coco import COCO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from paths import *  # noqa: F401,F403

IMG_DIR = os.path.join(ROOT, "data", "CarDD_yolo", "images")
ANN_DIR = os.path.join(ROOT, "data", "annotations")
OUT_DIR = os.path.join(ROOT, "data", "refine")
TAG = "m1"                 # m1: 흉내 낸 대략적 마스크 · m1b: YOLO 가 train 에서 실제로 그린 마스크 (--tag 로 바꿈)
WEIGHTS = os.path.join(ROOT, "models", "refine_m1.pt")
PRIOR = None               # m1b 에서 실제 대략적 마스크 (창 좌표, N×224×224)
REAL_P = 0.8               # 실제 마스크가 있는 정답에서 실제를 쓸 확률 (나머지는 흉내)
POST = "largest"           # 정제 후처리: largest = 가장 큰 조각만 (M1) · overlap = 원래 마스크와 겹치는 조각 모두 (M1-c)
OUT_TAG = None             # apply 결과 이름 (없으면 TAG)
ORDER = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]

WIN = 224          # 저장하는 창 크기 (박스 긴 변의 3배를 담음)
CTX_WIN = 3.0      # 창 = 박스 긴 변 × 3
CTX_IN = 2.0       # 모델 입력 = 박스 긴 변 × 2 (창 안에서 흔들며 자름)
IN = 128           # 모델 입력 크기
SMALL = 128 ** 2   # 이 면적 미만 예측만 정제
GRID_PX = 4 * 1000 / 640   # YOLO 640 입력의 마스크 격자 한 칸 = 원본(긴 변 1000)에서 약 6.25px


def imread(path):
    """한글 경로에서도 읽히게 (cv2.imread 는 Windows 한글 경로를 못 읽음)."""
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return im


def square_crop(img, cx, cy, side, out, interp):
    """(cx, cy) 중심 side×side 정사각형을 잘라 out×out 로. 밖은 0 으로 채움."""
    s = max(side, 1.0)
    M = np.array([[out / s, 0, out / 2 - cx * out / s], [0, out / s, out / 2 - cy * out / s]], np.float32)
    return cv2.warpAffine(img, M, (out, out), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ── 1. 학습용 창 추출 ─────────────────────────────────────────
def build():
    os.makedirs(OUT_DIR, exist_ok=True)
    coco = COCO(os.path.join(ANN_DIR, "instances_train2017.json"))
    cats = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
    ids = sorted(coco.getImgIds())
    rng = np.random.default_rng(0)
    hold = set(rng.choice(ids, size=len(ids) // 10, replace=False).tolist())   # 10% 는 체크포인트 고르기용
    anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=ids)) if a["area"] > 0]
    N = len(anns)
    X = np.lib.format.open_memmap(os.path.join(OUT_DIR, "win_img.npy"), "w+", np.uint8, (N, WIN, WIN, 3))
    Y = np.lib.format.open_memmap(os.path.join(OUT_DIR, "win_mask.npy"), "w+", np.uint8, (N, WIN, WIN))
    meta = []
    cur, im = None, None
    t0 = time.time()
    for i, a in enumerate(sorted(anns, key=lambda a: a["image_id"])):
        info = coco.imgs[a["image_id"]]
        if a["image_id"] != cur:
            cur = a["image_id"]; im = imread(os.path.join(IMG_DIR, "train", info["file_name"]))
        x, y, w, h = a["bbox"]
        side = max(w, h, 8.0) * CTX_WIN
        cx, cy = x + w / 2, y + h / 2
        X[i] = square_crop(im, cx, cy, side, WIN, cv2.INTER_AREA if side > WIN else cv2.INTER_LINEAR)
        m = coco.annToMask(a).astype(np.float32)
        Y[i] = (square_crop(m, cx, cy, side, WIN, cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        grid = GRID_PX * max(info["width"], info["height"]) / 1000.0      # 이 사진에서 YOLO 격자 한 칸 (원본 px)
        meta.append(dict(cls=ORDER.index(cats[a["category_id"]]), area=float(a["area"]), side=float(side),
                         cell=float(grid * WIN / side), px=float(WIN / side), hold=a["image_id"] in hold,
                         image_id=a["image_id"]))
        if i % 500 == 0:
            print("  %d/%d (%.0f초)" % (i, N, time.time() - t0))
    X.flush(); Y.flush()
    json.dump(meta, open(os.path.join(OUT_DIR, "win_meta.json"), "w"))
    print("저장: %d 개 (체크포인트용 %d)" % (N, sum(m["hold"] for m in meta)))


# ── 2. 대략적인 마스크 흉내 (YOLO 수준으로 뭉갬) ────────────────────
def coarse_prior(mask, cell, px, rng, area):
    """정답 마스크(창 좌표)를 실제 YOLO 마스크 수준으로 뭉갠다.

    YOLO 격자(1~1.6칸)로 줄였다 되돌리고, 경계를 손상 크기에 비례해(√면적의 0~8%) 늘리거나 줄이고 밀어 낸다.
    실제 R0-a val 의 짝지어진 마스크 IoU (XS 66.9 · S 72.3 · L 83.4) 에 맞춰 정한 값 (calib 로 확인).
    """
    m = mask.astype(np.float32)
    g = max(1, int(round(WIN / max(cell * rng.uniform(1.0, 1.6), 1e-3))))
    if g < WIN:
        m = cv2.resize(cv2.resize(m, (g, g), interpolation=cv2.INTER_AREA), (WIN, WIN), interpolation=cv2.INTER_LINEAR)
    m = (m > rng.uniform(0.35, 0.65)).astype(np.uint8)
    scale = math.sqrt(max(area, 1.0))
    r = int(round(rng.uniform(0, 0.08) * scale * px))
    if r > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        m = cv2.dilate(m, ker) if rng.random() < 0.5 else cv2.erode(m, ker)
    sh = rng.uniform(-1, 1, size=2) * 0.05 * scale * px
    M = np.array([[1, 0, sh[0]], [0, 1, sh[1]]], np.float32)
    return cv2.warpAffine(m, M, (WIN, WIN), flags=cv2.INTER_NEAREST)


def sample(Ximg, Ymask, meta, i, rng, train=True):
    """창 하나에서 모델 입력(128×128)과 정답을 만든다."""
    img, msk, mt = Ximg[i], Ymask[i], meta[i]
    if PRIOR is not None and mt.get("real") and (not train or rng.random() < REAL_P):
        prior = np.asarray(PRIOR[i])
    else:
        prior = coarse_prior(msk, mt["cell"], mt["px"], rng, mt["area"])
    base = WIN * CTX_IN / CTX_WIN
    if train:
        side = base * rng.uniform(0.85, 1.2)
        cx, cy = WIN / 2 + rng.uniform(-0.1, 0.1) * side, WIN / 2 + rng.uniform(-0.1, 0.1) * side
    else:
        side, cx, cy = base, WIN / 2, WIN / 2
    im = square_crop(img, cx, cy, side, IN, cv2.INTER_LINEAR)
    pr = square_crop(prior.astype(np.float32), cx, cy, side, IN, cv2.INTER_LINEAR)
    gt = square_crop(msk.astype(np.float32), cx, cy, side, IN, cv2.INTER_LINEAR)
    if train and rng.random() < 0.5:
        im, pr, gt = im[:, ::-1], pr[:, ::-1], gt[:, ::-1]
    return np.ascontiguousarray(im), np.ascontiguousarray(pr), np.ascontiguousarray(gt), mt["cls"]


def calib():
    """흉내 낸 대략적 마스크와 정답의 IoU (크기별). 실제 R0-a val: XS 66.9 · S 72.3 · L 83.4"""
    X = np.load(os.path.join(OUT_DIR, "win_img.npy"), mmap_mode="r")
    Y = np.load(os.path.join(OUT_DIR, "win_mask.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(OUT_DIR, "win_meta.json")))
    rng = np.random.default_rng(1)
    res = {"XS": [], "S": [], "L": []}
    for i in rng.choice(len(meta), 3000, replace=False):
        a = meta[i]["area"]; b = "XS" if a < 64 ** 2 else ("S" if a < 128 ** 2 else "L")
        _, pr, gt, _ = sample(X, Y, meta, i, rng, train=False)
        p, g = pr > 0.5, gt > 0.5
        u = (p | g).sum()
        if u: res[b].append((p & g).sum() / u)
    print("흉내 낸 대략적 마스크 IoU  " + " · ".join("%s %.1f%% (%d)" % (k, np.mean(v) * 100, len(v)) for k, v in res.items()))
    print("실제 R0-a (val, 짝지어진 것)  XS 66.9% · S 72.3% · L 83.4%")


def build_real(cache_name="cache_train_640_cardd_v8s_640_s42"):
    """정답마다 같은 유형·박스 IoU>=0.3 인 YOLO 예측 중 (창 안) 마스크 IoU 가 가장 큰 것을 대략적 마스크로 저장."""
    from pycocotools import mask as mu
    coco = COCO(os.path.join(ANN_DIR, "instances_train2017.json"))
    cats = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
    ids = sorted(coco.getImgIds())
    anns = sorted([a for a in coco.loadAnns(coco.getAnnIds(imgIds=ids)) if a["area"] > 0], key=lambda a: a["image_id"])
    meta = json.load(open(os.path.join(OUT_DIR, "win_meta.json")))
    assert len(anns) == len(meta) and all(a["image_id"] == m["image_id"] for a, m in zip(anns, meta)), "창 순서가 다름"
    Y = np.load(os.path.join(OUT_DIR, "win_mask.npy"), mmap_mode="r")
    cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
    P = np.lib.format.open_memmap(os.path.join(OUT_DIR, "win_prior_real.npy"), "w+", np.uint8, (len(anns), WIN, WIN))
    n_real, t0 = 0, time.time()
    for i, a in enumerate(anns):
        info = coco.imgs[a["image_id"]]; W, H = info["width"], info["height"]
        x, y, w, h = a["bbox"]; side = meta[i]["side"]; cx, cy = x + w / 2, y + h / 2
        best, bm = 0.0, None
        g = Y[i] > 0
        for cls, conf, box, poly in cache.get(info["file_name"], []):
            if cls != cats[a["category_id"]] or len(poly) < 6:
                continue
            b = [box[0], box[1], box[2] - box[0], box[3] - box[1]]
            if mu.iou([b], [a["bbox"]], [0])[0][0] < 0.3:
                continue
            mk = np.zeros((H, W), np.float32)
            cv2.fillPoly(mk, [np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
            pw = square_crop(mk, cx, cy, side, WIN, cv2.INTER_LINEAR) > 0.5
            u = (pw | g).sum()
            iou = (pw & g).sum() / u if u else 0
            if iou > best:
                best, bm = iou, pw
        if bm is not None:
            P[i] = bm.astype(np.uint8); meta[i]["real"] = True; meta[i]["real_iou"] = float(best); n_real += 1
        else:
            meta[i]["real"] = False
        if i % 1000 == 0:
            print("  %d/%d · 실제 마스크 %d (%.0f초)" % (i, len(anns), n_real, time.time() - t0))
    P.flush()
    json.dump(meta, open(os.path.join(OUT_DIR, "win_meta.json"), "w"))
    bins = {"XS": [], "S": [], "L": []}; have = {"XS": [0, 0], "S": [0, 0], "L": [0, 0]}
    for m in meta:
        b = "XS" if m["area"] < 64 ** 2 else ("S" if m["area"] < 128 ** 2 else "L")
        have[b][1] += 1
        if m.get("real"):
            have[b][0] += 1; bins[b].append(m["real_iou"])
    print("실제 마스크가 있는 정답: " + " · ".join("%s %d/%d" % (k, v[0], v[1]) for k, v in have.items()))
    print("train 위 실제 마스크 IoU: " + " · ".join("%s %.1f%%" % (k, np.mean(v) * 100) for k, v in bins.items()))
    print("(val 위 실제 R0-a, 짝지어진 것: XS 66.9% · S 72.3% · L 83.4%)")


# ── 3. 모델 ───────────────────────────────────────────────────
def make_model(pretrained=True):
    """pretrained=False: ImageNet 가중치를 내려받지 않음 (판정 때는 바로 refine_m1b.pt 로 덮어쓰므로 필요 없음, 11/19 웹용)."""
    import torch, torch.nn as nn, torch.nn.functional as F, torchvision

    def cbr(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Up(nn.Module):
        def __init__(self, i, skip, o):
            super().__init__(); self.c = nn.Sequential(cbr(i + skip, o), cbr(o, o))
        def forward(self, x, s):
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            return self.c(torch.cat([x, s], 1))

    class RefineNet(nn.Module):
        """입력: RGB(3) + 대략적 마스크(1) + 유형 원-핫(6). ResNet18(ImageNet) 인코더 + U-Net 디코더."""
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.conv1, self.bn1, self.relu, self.pool = r.conv1, r.bn1, r.relu, r.maxpool
            self.extra = nn.Conv2d(7, 64, 7, 2, 3, bias=False); nn.init.zeros_(self.extra.weight)   # 처음엔 RGB 만
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            self.stem = nn.Sequential(cbr(10, 32), cbr(32, 32))      # 원래 해상도 경로 (경계용)
            self.u4, self.u3, self.u2 = Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64)
            self.u1, self.u0 = Up(64, 64, 64), Up(64, 32, 32)
            self.head = nn.Conv2d(32, 1, 1)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, rgb, prior, onehot):
            x = (rgb - self.mean) / self.std
            ex = torch.cat([prior, onehot[:, :, None, None].expand(-1, -1, *prior.shape[-2:])], 1)
            s0 = self.stem(torch.cat([x, ex], 1))                       # 128
            x0 = self.relu(self.bn1(self.conv1(x) + self.extra(ex)))    # 64
            x1 = self.l1(self.pool(x0))                                 # 32
            x2 = self.l2(x1); x3 = self.l3(x2); x4 = self.l4(x3)        # 16, 8, 4
            d = self.u4(x4, x3); d = self.u3(d, x2); d = self.u2(d, x1); d = self.u1(d, x0); d = self.u0(d, s0)
            return self.head(d)

    return RefineNet()


def to_tensor(batch):
    import torch
    im = torch.from_numpy(np.stack([b[0] for b in batch])[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255  # BGR→RGB
    pr = torch.from_numpy(np.stack([b[1] for b in batch]))[:, None].float()
    gt = torch.from_numpy(np.stack([b[2] for b in batch]))[:, None].float()
    oh = torch.nn.functional.one_hot(torch.tensor([b[3] for b in batch]), 6).float()
    return im, pr, gt, oh


def train(epochs=12, bs=32, seed=0):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed)
    X = np.load(os.path.join(OUT_DIR, "win_img.npy"), mmap_mode="r")
    Y = np.load(os.path.join(OUT_DIR, "win_mask.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(OUT_DIR, "win_meta.json")))
    tr = [i for i, m in enumerate(meta) if not m["hold"]]
    ho = [i for i, m in enumerate(meta) if m["hold"] and m["area"] < SMALL]       # 체크포인트는 작은 손상으로 고름
    tr = tr + [i for i in tr if meta[i]["area"] < SMALL]                          # 작은 손상 2배
    net = make_model(); net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * math.ceil(len(tr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    best, t0, start = -1, time.time(), 0
    last = WEIGHTS.replace(".pt", "_last.pt")      # 매 에폭 전체 상태 (끊겨도 이어서 학습)
    if os.path.exists(last):
        st = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]; torch.set_rng_state(st["torch_rng"])
        best, start = st["best"], st["epoch"]
        print("이어서 학습: %d 에폭부터 (지금까지 최고 %.1f%%)" % (start + 1, best))
    print("학습 %d개(작은 손상 2배 포함) · 체크포인트용 작은 손상 %d개 · %d 에폭" % (len(tr), len(ho), epochs))
    for ep in range(start, epochs):
        order = rng.permutation(tr); tot = 0
        for k in range(0, len(order), bs):
            im, pr, gt, oh = to_tensor([sample(X, Y, meta, i, rng) for i in order[k:k + bs]])
            lo = net(im, pr, oh)
            p = torch.sigmoid(lo)
            dice = 1 - (2 * (p * gt).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + gt.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(lo, gt) + dice.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(im)
        miou_ref, miou_pri = evaluate(net, X, Y, meta, ho)
        print("에폭 %2d  손실 %.4f  체크포인트용 IoU: 정제 %.1f%% (대략적 마스크 %.1f%%)  %.0f초" % (
            ep + 1, tot / len(order), miou_ref, miou_pri, time.time() - t0))
        if miou_ref > best:
            best = miou_ref; torch.save(net.state_dict(), WEIGHTS)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep + 1,
                        best=best, rng=rng.bit_generator.state, torch_rng=torch.get_rng_state()), last)
    print("저장:", WEIGHTS, "최고 %.1f%%" % best)


def evaluate(net, X, Y, meta, idx):
    import torch
    net.eval(); rng = np.random.default_rng(123); r, p0 = [], []
    with torch.no_grad():
        for k in range(0, len(idx), 64):
            batch = [sample(X, Y, meta, i, rng, train=False) for i in idx[k:k + 64]]
            im, pr, gt, oh = to_tensor(batch)
            out = torch.sigmoid(net(im, pr, oh)) > 0.5
            g = gt > 0.5; q = pr > 0.5
            r += ((out & g).sum((1, 2, 3)) / (out | g).sum((1, 2, 3)).clamp(min=1)).tolist()
            p0 += ((q & g).sum((1, 2, 3)) / (q | g).sum((1, 2, 3)).clamp(min=1)).tolist()
    net.train()
    return float(np.mean(r) * 100), float(np.mean(p0) * 100)


# ── 4. 예측 캐시에 적용 ─────────────────────────────────────────
def apply(cache_name, split=None):
    import torch
    split = split or cache_name.split("_")[1]
    cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
    net = make_model(); net.load_state_dict(torch.load(WEIGHTS, map_location="cpu")); net.eval()
    out, n_ref, t0 = {}, 0, time.time()
    for fi, (fn, preds) in enumerate(cache.items()):
        im = None; new = []
        for cls, conf, box, poly in preds:
            if len(poly) < 6:
                new.append([cls, conf, box, poly]); continue
            pts = np.array(poly, np.float32).reshape(-1, 2)
            if cv2.contourArea(pts) >= SMALL:
                new.append([cls, conf, box, poly]); continue
            if im is None:
                im = imread(os.path.join(IMG_DIR, split, fn)); H, W = im.shape[:2]
            mk = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mk, [pts.round().astype(np.int32)], 1)
            ys, xs = np.nonzero(mk)
            if len(xs) == 0:
                new.append([cls, conf, box, poly]); continue
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            side = max(x1 - x0, y1 - y0, 8) * CTX_IN
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            rgb = square_crop(im, cx, cy, side, IN, cv2.INTER_LINEAR)
            pr = square_crop(mk.astype(np.float32), cx, cy, side, IN, cv2.INTER_LINEAR)
            t_im, t_pr, _, t_oh = to_tensor([(rgb, pr, pr, ORDER.index(cls))])
            with torch.no_grad():
                prob = torch.sigmoid(net(t_im, t_pr, t_oh))[0, 0].numpy()
            # 128 → 원본 좌표로 되돌림
            # 잘라 낼 때 쓴 변환 M (원본 → 128) 을 그대로 주고 WARP_INVERSE_MAP 으로 거꾸로 적용
            s = IN / side
            M = np.array([[s, 0, IN / 2 - cx * s], [0, s, IN / 2 - cy * s]], np.float32)
            back = cv2.warpAffine(prob, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # 입력 창 밖은 0 (창 = 원래 마스크의 2배 정사각형)
            ref = (back > 0.5).astype(np.uint8)
            cs, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cs = [c.reshape(-1, 2).astype(np.float32) for c in cs if len(c) >= 3]
            if not cs:
                new.append([cls, conf, box, poly]); continue
            if POST == "overlap":       # 원래 YOLO 마스크와 겹치는 조각 모두 (없으면 가장 큰 조각)
                keep = []
                for c in cs:
                    piece = np.zeros((H, W), np.uint8)
                    cv2.fillPoly(piece, [c.round().astype(np.int32)], 1)
                    if (piece & mk).any():
                        keep.append(c)
                keep = keep or [max(cs, key=cv2.contourArea)]
            else:
                keep = [max(cs, key=cv2.contourArea)]
            allp = np.concatenate(keep)
            bx = [float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max())]
            pg = [[round(float(v), 1) for v in c.reshape(-1)] for c in keep]
            new.append([cls, conf, [round(v, 1) for v in bx], pg[0] if len(pg) == 1 else pg])
            n_ref += 1
        out[fn] = new
        if fi % 100 == 0:
            print("  %d/%d · 정제 %d건 (%.0f초)" % (fi, len(cache), n_ref, time.time() - t0))
    dst = os.path.join(CACHE, cache_name + "_%s.json" % (OUT_TAG or TAG))
    json.dump(out, open(dst, "w"))
    print("저장:", dst, "· 정제 %d건 · %.0f초" % (n_ref, time.time() - t0))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if "--tag" in sys.argv:
        TAG = sys.argv[sys.argv.index("--tag") + 1]
        WEIGHTS = os.path.join(ROOT, "models", "refine_%s.pt" % TAG)
    if "--post" in sys.argv:
        POST = sys.argv[sys.argv.index("--post") + 1]
    if "--out" in sys.argv:
        OUT_TAG = sys.argv[sys.argv.index("--out") + 1]
    if TAG == "m1b" and cmd in ("train", "calib") and os.path.exists(os.path.join(OUT_DIR, "win_prior_real.npy")):
        PRIOR = np.load(os.path.join(OUT_DIR, "win_prior_real.npy"), mmap_mode="r")
    if cmd == "build_real": build_real()
    if cmd == "build": build()
    elif cmd == "calib": calib()
    elif cmd == "train":
        ep = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 12
        train(epochs=ep)
    elif cmd == "apply": apply(sys.argv[2])
