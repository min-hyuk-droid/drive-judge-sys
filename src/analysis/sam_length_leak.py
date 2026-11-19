# -*- coding: utf-8 -*-
"""SAM 예비 시험 뜯어 보기 — '정답박스' 가 길이에서 좋은 것이 SAM 덕인지, 정답 박스가 길이를 알려 줘서인지.

정답 박스 하나로 나오는 길이는 대각선을 넘기 어려움. 그래서 마스크 없이 재는 기준과 같은 조건의 YOLO 를 놓고 비교함.
  YOLO∩정답박스   YOLO 마스크를 정답 박스로 자른 것. '정답박스 → SAM' 과 같은 정보를 받은 YOLO
  정답박스 대각선  마스크 없이 박스만으로 잰 길이
  YOLO박스 대각선  마스크 없이 YOLO 박스만으로 잰 길이
  정답∩YOLO박스   박스 안에서 정답을 완벽히 그렸을 때. 마스크를 어떻게 고쳐도 넘을 수 없는 상한
또 예측 하나에 정답 조각 여러 개가 걸린 경우를 나눠서 큰 오차가 마스크 탓인지 조각 탓인지 봄.
사용  python -I src/analysis/sam_length_leak.py [val3k|cardd ...]   입력 data/cache/sam_masks_<set>_sam21_t_cardd_s3_last.json
"""
import collections as C
import json, os, sys
import numpy as np, cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import CACHE, RESULTS_EXP  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def length_px(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    h = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float64)
    return float(np.sqrt(((h[:, None] - h[None]) ** 2).sum(-1)).max())


def band(r, q):
    return float(np.exp(np.percentile(np.abs(np.log(np.maximum(r, 1e-3))), q)) - 1) * 100


def line(name, r):
    r = np.asarray(r)
    print("  %-16s n %4d  중앙값 ±%5.1f%%  90%% 폭 ±%6.1f%%  비율 중앙값 %.2f" % (name, len(r), band(r, 50), band(r, 90), np.median(r)))


res = {}
for SET in sys.argv[1:] or ["val3k", "cardd"]:
    S = json.load(open(os.path.join(CACHE, "sam_masks_%s_sam21_t_cardd_s3_last.json" % SET)))
    rows = []
    for fn, L in S.items():
        share = C.Counter(tuple(x["box"]) for x in L)
        for x in L:
            sz = x["size"]; dec = lambda c: mu.decode({"size": sz, "counts": c.encode()})
            gt = dec(x["gt"]["counts"]); lg = length_px(gt)
            ys, xs = np.nonzero(gt); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            yo = dec(x["YOLO"]); clip = np.zeros_like(yo); clip[y0:y1, x0:x1] = yo[y0:y1, x0:x1]
            b = x["box"]
            inb = np.zeros_like(gt); bx = [int(max(v, 0)) for v in b]; inb[bx[1]:bx[3] + 1, bx[0]:bx[2] + 1] = gt[bx[1]:bx[3] + 1, bx[0]:bx[2] + 1]
            rows.append(dict(fn=fn, g=x["g"], n=share[tuple(b)], lg=lg, YOLO=length_px(yo), 박스=length_px(dec(x["박스"])), 정답박스=length_px(dec(x["정답박스"])),
                             clip=length_px(clip), 상한=length_px(inb), 정답대각=float(np.hypot(x1 - x0, y1 - y0)), 욜로대각=float(np.hypot(b[2] - b[0], b[3] - b[1]))))
    R = lambda k, sel=None: [max(x[k], 1.0) / x["lg"] for x in (sel or rows)]
    print("\n[%s] 손상 %d (사진 %d)" % (SET, len(rows), len(S)))
    print(" 같은 정보 비교: 정답 박스를 받았을 때")
    line("정답박스 → SAM", R("정답박스")); line("YOLO∩정답박스", R("clip")); line("정답박스 대각선", R("정답대각"))
    print(" YOLO 박스만 받았을 때")
    line("YOLO 마스크", R("YOLO")); line("YOLO 박스 → SAM", R("박스")); line("YOLO박스 대각선", R("욜로대각")); line("정답∩YOLO박스(상한)", R("상한"))
    print(" 큰 오차의 출처: 예측 하나에 걸린 정답 조각 수")
    for name, f in (("1개", lambda x: x["n"] == 1), ("2개 이상", lambda x: x["n"] >= 2)):
        sel = [x for x in rows if f(x)]
        if sel:
            line("YOLO · " + name, R("YOLO", sel)); line("SAM박스 · " + name, R("박스", sel))
    y = np.array(R("YOLO")); big = np.abs(np.log(np.maximum(y, 1e-3))) > np.log(2)
    sel = [x for x, b in zip(rows, big) if b]
    print(" YOLO 길이가 2배 넘게 틀린 손상 %d개 (%.1f%%): 과대 %d · 과소 %d · 조각 2개 이상 %.0f%%" % (
        len(sel), 100 * big.mean(), int((y[big] > 1).sum()), int((y[big] < 1).sum()), 100 * np.mean([x["n"] >= 2 for x in sel]) if sel else 0))
    res[SET] = rows
json.dump(res, open(os.path.join(RESULTS_EXP, "sam_length_leak.json"), "w", encoding="utf-8"), ensure_ascii=False, default=float)
