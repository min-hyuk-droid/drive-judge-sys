# -*- coding: utf-8 -*-
"""최종 비교표 (S4 확정 후, 2026-11-07) — 피드백 '비교군 설정 · 제안 모델이 어디서 나은가'

표 1  CarDD test 374장 mask AP, 논문 구간(<128² · 128²~256² · >256², 논문 III-C 절). DCN+ 는 논문 표 IV·V 값(환경 다름).
      우리 모델은 신뢰도 0.01 이상 전 예측 (논문 비교 방식, paper_compare.py 와 같음).
표 2  AI Hub 실사진: 검증 6,000장(사진 수별 곡선) + 검사 9,935장(R0-a vs S4, 한 번만 잰 값).
그림  사진 수 → AP (검증 6,000장, 세 유형) → results/figures/final_compare/ap_curve.png (사진 없음, 숫자 그림만)
사용  python -I src/analysis/final_compare.py
"""
import contextlib, io, json, os, sys
import numpy as np
from pycocotools.cocoeval import COCOeval

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import CACHE, IMAGES, MODELS, RESULTS, RESULTS_EXP, REPORTS  # noqa: E402
import evalkit as ek  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
W = {"R0-a": "cardd_v8s_640_s42", "S2": "cardd_s2_last", "S3": "cardd_s3_last", "S4": "cardd_s4_last"}
N_PHOTO = {"R0-a": 0, "C3": 5000, "S2": 20000, "S3": 60000, "S4": 157547}
DCN = dict(AP=57.0, AP50=77.7, AP75=58.4, S=34.6, M=44.0, L=71.6, dent=40.5, scratch=34.3, crack=16.6, **{"glass shatter": 89.6, "lamp broken": 70.8, "tire flat": 90.0})
E2M1B = dict(AP=57.0, AP50=77.1, AP75=55.7, S=34.3, M=49.9, L=61.3, dent=35.9, scratch=31.1, crack=20.5, **{"glass shatter": 92.3, "lamp broken": 73.6, "tire flat": 88.7})
OUT = os.path.join(RESULTS, "figures", "final_compare")
os.makedirs(OUT, exist_ok=True)


def predict01(w, gt):
    """CarDD test 전 예측 (신뢰도 0.01) → cache_test_640_<w>.json (기존 R0-a 캐시와 같은 형식 · 설정)."""
    out = os.path.join(CACHE, "cache_test_640_%s.json" % w)
    if os.path.exists(out):
        return out
    from ultralytics import YOLO
    import run_photo as rp
    m = YOLO(os.path.join(MODELS, w + ".pt")); names = {i: n.replace("_", " ").strip().lower() for i, n in m.names.items()}
    res = {}
    for fn in gt.files:
        r = m.predict(rp.imread(os.path.join(IMAGES["test"], fn)), imgsz=640, conf=0.01, iou=0.7, max_det=100, verbose=False, device="cpu")[0]
        items = []
        if r.boxes is not None and len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
            polys = r.masks.xy if r.masks is not None else [None] * len(xy)
            for i in range(len(xy)):
                if polys[i] is not None and len(polys[i]) >= 3:
                    items.append([names[cl[i]], float(cf[i]), [float(v) for v in xy[i]], [float(v) for v in polys[i].reshape(-1)]])
        res[fn] = items
    json.dump(res, open(out, "w", encoding="utf-8"))
    return out


def coco_paper_bins(path, gt):
    cache = json.load(open(path))
    _, res = ek.run_pipeline(cache, gt, tau=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt.coco, gt.coco.loadRes(res), "segm")
        E.params.areaRng = [[0, 1e10], [0, 128 ** 2], [128 ** 2, 256 ** 2], [256 ** 2, 1e10]]
        E.params.areaRngLbl = ["all", "small", "medium", "large"]
        E.evaluate(); E.accumulate(); E.summarize()
    s = E.stats * 100
    R = dict(AP=s[0], AP50=s[1], AP75=s[2], S=s[3], M=s[4], L=s[5])
    prec = E.eval["precision"]
    for k, cid in enumerate(E.params.catIds):
        p = prec[:, :, k, 0, -1]; p = p[p > -1]
        R[gt.cats[cid]] = float(p.mean() * 100)
    return R


gt = ek.GT("test")
T1 = {"DCN+ (논문)": DCN, "E2+M1-b (현재 웹)": E2M1B}
for k, w in W.items():
    T1[k] = coco_paper_bins(predict01(w, gt), gt)
    print("CarDD test", k, round(T1[k]["AP"], 1), flush=True)

keys = ["AP", "AP50", "AP75", "S", "M", "L", "dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
L = ["최종 비교표 (2026-11-07, 최종 검출기 S4 확정 후)", "=" * 69, "",
     "표 1. CarDD test 374장 mask AP (논문 구간 S <128² · M 128²~256² · L >256², 신뢰도 필터 없음)",
     "     DCN+ = 논문 표 IV·V ResNet-101 (MMDetection, 다른 환경의 보고값). E2+M1-b 는 10/7 측정(세 모델 앙상블 + 마스크 정제).",
     "     R0-a · S2~S4 는 단일 YOLOv8s 640.", ""]
L.append("%-18s" % "" + "".join("%9s" % k.replace("glass shatter", "glass").replace("lamp broken", "lamp").replace("tire flat", "tire") for k in keys))
for n, R in T1.items():
    L.append("%-18s" % n + "".join("%9.1f" % R[k] for k in keys))

ev = json.load(open(os.path.join(RESULTS_EXP, "aihub_s2_eval.json"), encoding="utf-8"))["모델"]
te = json.load(open(os.path.join(RESULTS_EXP, "aihub_test_eval.json"), encoding="utf-8"))["결과"]
G = ["scratch", "dent", "깨짐"]
L += ["", "표 2. AI Hub 실사진 (scratch / dent / 깨짐)",
      "  검증 6,000장 AP · val3kB 찾기 (오경보를 R0-a 0.25 와 같게 맞춘 문턱값)", "  %-6s %8s   %-20s %-20s" % ("", "AI Hub 사진", "AP", "찾기")]
for k in ["R0-a", "C3", "S2", "S3", "S4"]:
    L.append("  %-6s %8s   %-20s %-20s" % (k, "{:,}".format(N_PHOTO[k]), " / ".join("%.1f" % ev[k][g]["AP"] for g in G), " / ".join("%.1f" % ev[k][g]["찾기"] for g in G)))
a = te["AI Hub 검사"]
L += ["  검사 9,935장 (한 번만 잼)",
      "  R0-a   AP %s · 찾기 %s · 오경보 %s" % tuple(" / ".join("%.1f" % a[g][m][0] for g in G) for m in ("AP", "찾기", "오경보")),
      "  S4     AP %s · 찾기 %s · 오경보 %s" % tuple(" / ".join("%.1f" % a[g][m][1] for g in G) for m in ("AP", "찾기", "오경보")),
      "  차 ±2σ AP %s" % " / ".join("%+.1f ±%.1f" % (a[g]["AP"][1] - a[g]["AP"][0], a[g]["AP2σ"]) for g in G)]
L += ["", "해석 (2026-11-07)",
      "  1) 실사진(AI Hub)에서는 S4 가 R0-a 보다 크게 나음: 검사 AP dent +27.2 · 깨짐 +41.1 (2σ 2.0 · 2.2). 손상 위치까지 맞힌 비율도 2~4배.",
      "     DCN+ 는 CarDD 로만 학습 · 평가된 보고값이라 실사진 점수가 없음. CarDD 로만 학습한 R0-a 가 실사진 dent 찾기 35% 였으므로",
      "     'CarDD 전용 모델은 실사진에서 약하다' 는 R0-a 로 보였고, 그 약점을 줄인 것이 S4 (35 → 72%).",
      "  2) 대신 CarDD test 정밀 마스크 AP 는 S4 가 낮음: 50.4 vs R0-a 53.3, 작은 손상(<128²) 11.5 vs 22.6, crack 7.5 vs 17.4.",
      "     시드만 바꾼 R0-a vs R0-b 차이(학습 노이즈): AP 0.3 · 작은 손상 8.1 · crack 2.0 → 세 차이 모두 이보다 큼. 실제 하락으로 봄.",
      "     사진 수를 늘릴수록 작은 손상 · crack 이 계속 내려감 (S2 13.8 · 11.9 → S3 12.4 · 8.4 → S4 11.5 · 7.5).",
      "     원인 추정(검증 안 함): AI Hub 정답 윤곽이 CarDD 보다 굵고 뭉툭해 마스크 모양이 그쪽으로 옮겨 감. CarDD 정답 밖 예측 0.24 → 0.80/장 과 같은 방향.",
      "     CarDD 에서 '손상 있는 사진 찾기' 는 그대로 높음 (test 93.4 / 96.8 / 98.8) — 찾는 능력이 아니라 경계 정밀도가 내려간 것.",
      "  3) 정리: 서비스 대상(실사진)에서 크게 얻고, 근접 사진(CarDD)의 가는 균열 경계에서 일부 잃음."]
txt ="\n".join(L)
print(txt)
open(os.path.join(REPORTS, "최종_비교표.txt"), "w", encoding="utf-8").write(txt + "\n")
json.dump(dict(CarDD_test=T1), open(os.path.join(RESULTS_EXP, "final_compare.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 그림: 사진 수 → AP (검증 6,000장). x 는 로그 축, R0-a(0장)는 왼쪽 끝에 따로 표시
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
COL = {"scratch": "#2a78d6", "dent": "#eb6834", "깨짐": "#1baf7a"}
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
xs = {"R0-a": 1500, "C3": 5000, "S2": 20000, "S3": 60000, "S4": 157547}
for g in G:
    x = [xs[k] for k in xs]; y = [ev[k][g]["AP"] for k in xs]
    ax.plot(x, y, "-", color=COL[g], lw=2)
    ax.plot(x, y, "o", color=COL[g], ms=8, mec="#fcfcfb", mew=2)
    dy = {"scratch": 0, "dent": -9, "깨짐": 9}[g]
    ax.annotate("%s %.1f" % (g, y[-1]), (x[-1], y[-1]), xytext=(10, dy), textcoords="offset points", va="center", fontsize=10, color="#0b0b0b")
    ax.annotate("%.1f" % y[0], (x[0], y[0]), xytext=(-10, 0), textcoords="offset points", va="center", ha="right", fontsize=9, color="#52514e")
ax.set_xscale("log")
ax.set_xticks(list(xs.values())); ax.set_xticklabels(["0장\n(R0-a)", "5천\n(C3)", "2만\n(S2)", "6만\n(S3)", "15.7만\n(S4)"], fontsize=9, color="#52514e")
ax.minorticks_off(); ax.set_xlim(1000, 400000); ax.set_ylim(30, 102)
ax.set_ylabel("사진 단위 AP (%)", color="#52514e"); ax.tick_params(axis="y", colors="#52514e")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c9c8c2")
ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
ax.set_title("추가한 AI Hub 실사진 수에 따른 AP (AI Hub 검증 6,000장)", fontsize=12, loc="left", color="#0b0b0b")
ax.text(0, -0.24, "출처: 한국지능정보사회진흥원 '차량 파손 이미지 데이터' (AI Hub). 모든 모델은 CarDD 학습 2,816장 포함, 30 에폭.",
        transform=ax.transAxes, fontsize=8, color="#52514e")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "ap_curve.png"), facecolor=fig.get_facecolor()); plt.close(fig)
print("그림", os.path.join(OUT, "ap_curve.png"))
