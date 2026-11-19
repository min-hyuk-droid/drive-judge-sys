# -*- coding: utf-8 -*-
"""개선 실험 평가 도구.

파이프라인 (배포 시 실제로 거치는 순서)
    저장된 예측  ->  신뢰도 임계값 tau  ->  같은 유형 병합  ->  마스크 팽창  ->  출력

평가
    표준 지표   Mask mAP50-95 (pycocotools, 파이프라인 출력 기준)
    판정 지표   미탐(전체·작은·얇은) / 오탐 / 중복검출 / 항목 수·등급 불일치 / 면적비

노이즈
    판정 지표  : 이미지 단위 부트스트랩 (복원추출)
    mAP       : 이미지 절반 무작위 분할 반복 (평가 1회 + 누적만 반복)
    두 설정 비교는 같은 이미지 표본에서 차이를 재는 '짝지은' 방식으로 한다.
"""
import json, os, collections
import numpy as np
import cv2
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import contextlib, io

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
S_TH = 128 ** 2
THIN = 0.25
G1, G2 = 11.87, 28.78
PRIORITY = ["crack", "dent", "scratch"]
REPAIR = {"crack": "교체·용접", "dent": "판금+도색", "scratch": "도색",
          "glass shatter": "교체", "lamp broken": "교체", "tire flat": "교체"}

def grade(p): return 0 if p < G1 else (2 if p > G2 else 1)

def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0., ix2 - ix1), max(0., iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.

# ── 정답 ──────────────────────────────────────────────────
class GT:
    def __init__(self, split):
        self.path = os.path.join(ANN, "instances_%s2017.json" % split)
        self.j = json.load(open(self.path, encoding="utf-8"))
        self.cats = {c["id"]: c["name"] for c in self.j["categories"]}
        self.cat_id = {v: k for k, v in self.cats.items()}
        self.imgs = {im["file_name"]: im for im in self.j["images"]}
        per = collections.defaultdict(list)
        for a in self.j["annotations"]:
            per[a["image_id"]].append(a)
        self.items = {}
        for fn, im in self.imgs.items():
            L = []
            for a in per[im["id"]]:
                seg = a["segmentation"][0] if a.get("segmentation") else []
                comp = None
                if len(seg) >= 6:
                    pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
                    ar, pe = cv2.contourArea(pts), cv2.arcLength(pts, True)
                    comp = 4 * np.pi * ar / (pe * pe) if pe > 0 else None
                x, y, w, h = a["bbox"]
                L.append(dict(cls=self.cats[a["category_id"]], box=[x, y, x+w, y+h],
                              area=float(a["area"]), small=a["area"] < S_TH,
                              thin=(comp is not None and comp < THIN)))
            self.items[fn] = L
        with contextlib.redirect_stdout(io.StringIO()):
            self.coco = COCO(self.path)
        self.files = sorted(self.imgs)

# ── 파이프라인 ────────────────────────────────────────────
_kernels = {}
def _kern(r):
    if r not in _kernels:
        _kernels[r] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
    return _kernels[r]

def _polys(poly):
    """예측의 다각형 칸 → 다각형 목록. 기존 캐시는 평평한 좌표 목록 하나, 정제 M1-c 는 다각형 여러 개."""
    if poly and isinstance(poly[0], list):
        return [q for q in poly if len(q) >= 6]
    return [poly] if len(poly) >= 6 else []


def run_pipeline(cache, gt, tau=0.25, merge=None, dilate=0, need_rle=True, suppress=None, cross=False):
    """저장된 예측에 후처리를 적용한 출력을 만든다.

    merge  : None 이면 병합 안 함. 숫자면 같은 유형끼리
             (교집합 / 작은 쪽 면적) >= merge 일 때 하나로 합친다.
             어노테이션 규칙 '같은 부품의 같은 손상은 하나로'와 같은 원리.
    dilate : 마스크 경계를 r 화소만큼 넓힌다.
    suppress : None 이면 안 함. 숫자면 신뢰도 높은 것부터 남기고,
             이미 남긴 예측과 (교집합 / 작은 쪽 면적) >= suppress 인 예측은 버린다.
             병합과 달리 마스크를 합치지 않는다.
    cross  : True 면 억제를 유형과 상관없이 적용한다 (dent 안의 scratch 같은 겹침).
    """
    out, coco_res = {}, []
    for fn in gt.files:
        im = gt.imgs[fn]; W, H = im["width"], im["height"]
        preds = [p for p in cache.get(fn, []) if p[1] >= tau and _polys(p[3])]
        masks, meta = [], []
        for cls, conf, box, poly in preds:
            mk = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mk, [np.array(q, np.float32).reshape(-1, 2).round().astype(np.int32) for q in _polys(poly)], 1)
            if mk.any():
                masks.append(mk); meta.append([cls, conf])
        # 겹친 예측 억제 (신뢰도 높은 것부터 남김)
        if suppress is not None and masks:
            order = sorted(range(len(masks)), key=lambda i: -meta[i][1])
            km, kmeta = [], []
            for i in order:
                m_i = masks[i]; a_i = m_i.sum(); drop = False
                for j in range(len(km)):
                    if not cross and kmeta[j][0] != meta[i][0]: continue
                    inter = np.logical_and(m_i, km[j]).sum()
                    if inter > 0 and inter / max(1, min(a_i, km[j].sum())) >= suppress:
                        drop = True; break
                if not drop:
                    km.append(m_i); kmeta.append(list(meta[i]))
            masks, meta = km, kmeta
        # 같은 유형 병합 (신뢰도 높은 것부터)
        if merge is not None and masks:
            order = sorted(range(len(masks)), key=lambda i: -meta[i][1])
            km, kmeta = [], []
            for i in order:
                m_i = masks[i]; a_i = m_i.sum(); hit = False
                for j in range(len(km)):
                    if kmeta[j][0] != meta[i][0]: continue
                    inter = np.logical_and(m_i, km[j]).sum()
                    if inter > 0 and inter / max(1, min(a_i, km[j].sum())) >= merge:
                        km[j] = np.maximum(km[j], m_i); hit = True; break
                if not hit:
                    km.append(m_i.copy()); kmeta.append(list(meta[i]))
            masks, meta = km, kmeta
        recs = []
        for mk, (cls, conf) in zip(masks, meta):
            if dilate > 0:
                mk = cv2.dilate(mk, _kern(dilate))
            ys, xs = np.nonzero(mk)
            if len(xs) == 0: continue
            box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            area = float(len(xs))
            recs.append(dict(cls=cls, conf=conf, box=box, area=area))
            if need_rle:
                rle = mu.encode(np.asfortranarray(mk))
                rle["counts"] = rle["counts"].decode("ascii")
                coco_res.append(dict(image_id=im["id"], category_id=gt.cat_id[cls],
                                     segmentation=rle, score=conf))
        out[fn] = recs
    return out, coco_res

# ── 표준 지표: mAP ────────────────────────────────────────
class MapEval:
    """평가는 한 번, 부분집합 누적은 여러 번."""
    def __init__(self, gt, coco_res):
        self.gt = gt
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.coco.loadRes(coco_res) if coco_res else None
            self.E = COCOeval(gt.coco, dt, "segm")
            self.E.evaluate()
        self.all_ids = list(self.E.params.imgIds)

    def mAP(self, ids=None):
        """ids 가 주어지면 그 이미지들만으로 집계한다 (중복 허용 → 부트스트랩 가능).

        pycocotools 의 accumulate(p) 는 p.imgIds 의 '순서 위치'로 evalImgs 를 꺼내므로
        부분집합을 넘기면 실제로는 앞쪽 N 장이 집계된다. 그래서 evalImgs 를
        고른 이미지 순서대로 직접 다시 엮어 넣는다.
        """
        E = self.E
        if ids is None:
            with contextlib.redirect_stdout(io.StringIO()):
                E.accumulate(); E.summarize()
            return float(E.stats[0]) * 100
        pe = E._paramsEval
        pos = {iid: n for n, iid in enumerate(pe.imgIds)}
        sel = [pos[i] for i in ids]
        K0, A0, I0 = len(pe.catIds if pe.useCats else [-1]), len(pe.areaRng), len(pe.imgIds)
        saved = (E.evalImgs, list(pe.imgIds), list(E.params.imgIds))
        new = []
        for k in range(K0):
            for a in range(A0):
                base = k * A0 * I0 + a * I0
                new.extend(saved[0][base + i] for i in sel)
        fake_ids = list(range(len(sel)))            # 중복 이미지도 서로 다른 칸으로 취급
        try:
            E.evalImgs = new
            pe.imgIds = fake_ids; E.params.imgIds = fake_ids
            with contextlib.redirect_stdout(io.StringIO()):
                E.accumulate(); E.summarize()
            return float(E.stats[0]) * 100
        finally:
            E.evalImgs, pe.imgIds, E.params.imgIds = saved[0], saved[1], saved[2]

    def per_class(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.E.accumulate(self.E.params)
        prec = self.E.eval["precision"]      # [T, R, K, A, M]
        out = {}
        for k, cid in enumerate(self.E.params.catIds):
            pk = prec[:, :, k, 0, -1]
            pk = pk[pk > -1]
            out[self.gt.cats[cid]] = float(pk.mean() * 100) if pk.size else float("nan")
        return out

# ── 판정 지표 (이미지 단위로 쌓아 두고 부트스트랩) ─────────
def image_stats(out, gt, iou_m=0.5):
    """이미지마다 합산 가능한 수치를 만든다."""
    rows = {}
    for fn in gt.files:
        im = gt.imgs[fn]; W, H = im["width"], im["height"]
        G = [dict(g, used=False) for g in gt.items[fn]]
        P = [dict(p, used=False) for p in out.get(fn, [])]
        tp = mc = 0; ratios = []
        for p in sorted(P, key=lambda z: -z["conf"]):
            best, bi = 0., -1
            for gi, g in enumerate(G):
                if g["used"]: continue
                v = box_iou(p["box"], g["box"])
                if v > best: best, bi = v, gi
            if best >= iou_m:
                g = G[bi]; g["used"] = True; p["used"] = True
                if g["cls"] == p["cls"]:
                    tp += 1; ratios.append(p["area"] / max(g["area"], 1.))
                else:
                    mc += 1
        fn_all = sum(1 for g in G if not g["used"])
        fn_small = sum(1 for g in G if not g["used"] and g["small"])
        fn_thin = sum(1 for g in G if not g["used"] and g["thin"])
        n_small = sum(1 for g in G if g["small"]); n_thin = sum(1 for g in G if g["thin"])
        fp = dup = 0
        for p in P:
            if p["used"]: continue
            fp += 1
            for g in G:
                if g["used"] and box_iou(p["box"], g["box"]) >= 0.1:
                    dup += 1; break
        def verdict(items):
            if not items: return 0, -1, "-"
            r = sum(x["area"] for x in items) / (W * H) * 100
            kinds = {x["cls"] for x in items}
            sev = next((c for c in PRIORITY if c in kinds), sorted(kinds)[0])
            return len(items), grade(r), REPAIR.get(sev, "-")
        gn, gg, gd = verdict(G); pn, pg, pd = verdict(P)
        rows[fn] = dict(n_gt=len(G), tp=tp, mc=mc, fn=fn_all, fp=fp, dup=dup,
                        n_small=n_small, fn_small=fn_small, n_thin=n_thin, fn_thin=fn_thin,
                        item_bad=int(gn != pn), grade_ok=int(gg >= 0 and pg >= 0),
                        grade_bad=int(gg >= 0 and pg >= 0 and gg != pg),
                        rep_ok=int(gd != "-" and pd != "-"),
                        rep_bad=int(gd != "-" and pd != "-" and gd != pd),
                        n_pred=len(P), ratios=ratios)
    return rows

def summarize(rows, files=None):
    files = files if files is not None else list(rows)
    S = collections.Counter()
    ratios = []
    for f in files:
        r = rows[f]
        for k, v in r.items():
            if k != "ratios": S[k] += v
        ratios += r["ratios"]
    n = len(files)
    g = lambda a, b: (S[a] / S[b] * 100) if S[b] else float("nan")
    return dict(
        미탐률=g("fn", "n_gt"),
        작은손상_미탐률=g("fn_small", "n_small"),
        얇은손상_미탐률=g("fn_thin", "n_thin"),
        오분류율=g("mc", "n_gt"),
        오탐_장당=S["fp"] / n,
        중복검출_장당=S["dup"] / n,
        항목수_불일치=S["item_bad"] / n * 100,
        등급_불일치=g("grade_bad", "grade_ok"),
        수리판정_불일치=g("rep_bad", "rep_ok"),
        면적비_중앙값=float(np.median(ratios)) if ratios else float("nan"),
    )

def bootstrap(rows, n=300, seed=0):
    rng = np.random.default_rng(seed)
    files = list(rows)
    vals = collections.defaultdict(list)
    for _ in range(n):
        pick = [files[i] for i in rng.integers(0, len(files), len(files))]
        for k, v in summarize(rows, pick).items():
            vals[k].append(v)
    return {k: float(np.nanstd(v)) for k, v in vals.items()}

def paired_bootstrap(rows_a, rows_b, n=300, seed=0):
    """같은 이미지 표본에서 (b - a) 의 분포."""
    rng = np.random.default_rng(seed)
    files = list(rows_a)
    diffs = collections.defaultdict(list)
    for _ in range(n):
        pick = [files[i] for i in rng.integers(0, len(files), len(files))]
        sa, sb = summarize(rows_a, pick), summarize(rows_b, pick)
        for k in sa:
            diffs[k].append(sb[k] - sa[k])
    return {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in diffs.items()}

def map_noise(ev, n=100, seed=0):
    """mAP 의 부트스트랩 표준편차 (이미지 복원추출)."""
    rng = np.random.default_rng(seed)
    ids = np.array(ev.all_ids)
    return float(np.std([ev.mAP(rng.choice(ids, size=len(ids), replace=True)) for _ in range(n)]))

def paired_map_noise(ev_a, ev_b, n=100, seed=0):
    """같은 이미지 표본에서 (b - a) mAP 차이의 평균과 표준편차 (부트스트랩)."""
    rng = np.random.default_rng(seed)
    ids = np.array(ev_a.all_ids)
    d = []
    for _ in range(n):
        s = rng.choice(ids, size=len(ids), replace=True)
        d.append(ev_b.mAP(s) - ev_a.mAP(s))
    return float(np.mean(d)), float(np.std(d))
