# -*- coding: utf-8 -*-
"""SAM 예비 시험 그림 — 사전등록 docs/analysis/SAM_길이오차_사전등록.txt '그림'

'SAM 이 이김 / 비김 / 짐' 을 길이 오차로 나눈 뒤 (|log 비율| 차이가 log 1.1 을 넘으면 승패) 각 경우에서 무작위로 뽑음. 잘 된 것만 고르지 않으려고 씨앗을 고정하고 비율을 함께 적음.
칸: 정답(초록) · YOLO 마스크(빨강) · YOLO 박스 → SAM(파랑) · 마스크 안쪽 점 → SAM(주황)
출력 results/figures/sam_length/<set>_<경우>.png · shares.json  ※ CarDD · AI Hub 사진이 들어가므로 저장소에 올리지 않음
사용 python -I src/analysis/sam_length_gallery.py
"""
import json, os, sys
import numpy as np, cv2
from pycocotools import mask as mu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import CACHE, DATA, IMAGES, RESULTS  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
OUT = os.path.join(RESULTS, "figures", "sam_length")
os.makedirs(OUT, exist_ok=True)
PER = 4
COL = {"정답": (40, 200, 60), "YOLO": (230, 40, 40), "박스": (40, 90, 240), "점": (245, 150, 20)}


def length_px(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    h = cv2.convexHull(np.vstack(cs)).reshape(-1, 2).astype(np.float64)
    return float(np.sqrt(((h[:, None] - h[None]) ** 2).sum(-1)).max())


def draw(rgb, m, c):
    o = rgb.copy(); o[m > 0] = (0.55 * o[m > 0] + 0.45 * np.array(c)).astype(np.uint8)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cs, -1, c, max(2, rgb.shape[1] // 400))
    return o


shares = {}
for SET in ("val3k", "cardd"):
    S = json.load(open(os.path.join(CACHE, "sam_masks_%s_sam21_t_cardd_s3_last.json" % SET)))
    D = IMAGES["val"] if SET == "cardd" else os.path.join(DATA, "aihub_full", SET, "images")
    items = []
    for fn, L in S.items():
        for x in L:
            sz = x["size"]; dec = lambda c: mu.decode({"size": sz, "counts": c.encode()})
            lg = length_px(dec(x["gt"]["counts"]))
            ly, ls = max(length_px(dec(x["YOLO"])), 1.0), max(length_px(dec(x["박스"])), 1.0)
            ey, es = abs(np.log(ly / lg)), abs(np.log(ls / lg))
            case = "SAM이김" if ey - es > np.log(1.1) else "SAM짐" if es - ey > np.log(1.1) else "비김"
            items.append(dict(fn=fn, x=x, lg=lg, ly=ly, ls=ls, case=case))
    n = len(items); shares[SET] = {}
    rng = np.random.default_rng(0)
    for case in ("SAM이김", "비김", "SAM짐"):
        C = [i for i in items if i["case"] == case]
        shares[SET][case] = dict(수=len(C), 비율=round(100 * len(C) / n, 1))
        pick = [C[j] for j in rng.permutation(len(C))[:PER]]
        fig, ax = plt.subplots(len(pick), 4, figsize=(13, 3.2 * len(pick)), squeeze=False)
        for r, it in enumerate(pick):
            x = it["x"]; sz = x["size"]; dec = lambda c: mu.decode({"size": sz, "counts": c.encode()})
            rgb = cv2.imdecode(np.fromfile(os.path.join(D, it["fn"]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            gt = dec(x["gt"]["counts"]); ms = dict(정답=gt, YOLO=dec(x["YOLO"]), 박스=dec(x["박스"]), 점=dec(x["점"]))
            ys, xs = np.nonzero(gt | ms["YOLO"] | ms["박스"]); pad = int(0.25 * max(xs.max() - xs.min(), ys.max() - ys.min())) + 20
            y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
            lab = dict(정답="정답 %s  %dpx" % (x["g"], it["lg"]), YOLO="YOLO  ×%.2f" % (it["ly"] / it["lg"]), 박스="박스→SAM  ×%.2f" % (it["ls"] / it["lg"]),
                       점="점→SAM  ×%.2f" % (max(length_px(ms["점"]), 1.0) / it["lg"]))
            for c, k in enumerate(ms):
                ax[r][c].imshow(draw(rgb, ms[k], COL[k])[y0:y1, x0:x1]); ax[r][c].set_title(lab[k], fontsize=10); ax[r][c].axis("off")
        fig.suptitle("%s · %s  (전체 손상 %d개 중 %.1f%%, 무작위 %d개, ×는 정답 길이 대비)" % (SET, case, n, shares[SET][case]["비율"], len(pick)), fontsize=12)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "%s_%s.png" % (SET, case)), dpi=110); plt.close(fig)
    print(SET, n, shares[SET])
json.dump(shares, open(os.path.join(OUT, "shares.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
