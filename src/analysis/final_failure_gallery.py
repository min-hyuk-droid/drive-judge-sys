# -*- coding: utf-8 -*-
"""처음 모델(R0-a)이 놓친 실사진이 S4 에서 나아졌는가 — 피드백 '실패 사례를 그림으로'

AI Hub 검사 9,935장 (이미 한 번 잰 예측 캐시를 그대로 씀, 새 판단에 쓰지 않음).
경우는 미리 정함 (유형 g 마다, R0-a 문턱값 0.25 · S4 는 검사에 쓴 고정 문턱값):
  고침     g 가 있는 사진, R0-a 놓침 → S4 찾음
  둘다놓침 g 가 있는 사진, 둘 다 놓침
  나빠짐   g 가 있는 사진, R0-a 찾음 → S4 놓침
  새오경보 g 가 없는 사진, R0-a 안 냄 → S4 가 g 를 냄
각 경우에서 무작위 3장 (seed 0), 경우별 비율을 함께 적음. 잘 된 것만 고르지 않음.
칸: 정답(초록) · R0-a(빨강) · S4(파랑), 그 유형만 그림.
'고침' 은 사진 단위 기준이라 위치가 틀려도 들어감 → S4 마스크가 정답과 IoU 0.1 이상 겹치는지(위치 맞음)도 세어 함께 적음.
출력 results/figures/final_failure/<유형>_<경우>.png · shares.json
※ AI Hub 사진이 들어감 → 결과 그림은 저장소에 올리지 않음. 출처 표기: 한국지능정보사회진흥원.
사용 python -I src/analysis/final_failure_gallery.py
"""
import json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from paths import CACHE, DATA, RESULTS, RESULTS_EXP  # noqa: E402
import aihub_eval as E  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
D = os.path.join(DATA, "aihub_full", "test")
OUT = os.path.join(RESULTS, "figures", "final_failure")
os.makedirs(OUT, exist_ok=True)
TH = {"R0-a": {g: 0.25 for g in E.GROUPS}, "S4": json.load(open(os.path.join(RESULTS_EXP, "aihub_test_th.json"), encoding="utf-8"))}
C = {k: json.load(open(os.path.join(CACHE, "cache_aihubfulltest_%s.json" % w))) for k, w in (("R0-a", "cardd_v8s_640_s42"), ("S4", "cardd_s4_last"))}
COL = {"정답": (40, 200, 60), "R0-a": (230, 40, 40), "S4": (40, 90, 240)}
PER = 3

rows = []
for f in sorted(os.listdir(os.path.join(D, "labels"))):
    d = json.load(open(os.path.join(D, "labels", f), encoding="utf-8")); fn = d["images"]["file_name"]
    gts = [(E.AIHUB[a["damage"]], [np.array(r, np.float32).reshape(-1, 2) for seg in a["segmentation"] for r in seg]) for a in d["annotations"]]
    rows.append(dict(fn=fn, gts=gts, P={k: C[k].get(fn, []) for k in C}))


def best(preds, g):
    return max([p[1] for p in preds if E.GROUP.get(p[0]) == g] or [0.0])


def raster(polys, hw):
    m = np.zeros(hw, np.uint8)
    for pg in polys:
        cv2.fillPoly(m, [np.round(pg).astype(np.int32)], 1)
    return m


def loc_ok(r, g, hw):
    """S4 의 g 예측 중 하나라도 g 정답과 마스크 IoU 0.1 이상이면 위치 맞음."""
    G = [raster(ps, hw) for t, ps in r["gts"] if t == g]
    for p in r["P"]["S4"]:
        if E.GROUP.get(p[0]) == g and p[1] >= TH["S4"][g]:
            m = raster([np.array(p[3], np.float32).reshape(-1, 2)], hw)
            for q in G:
                u = (m | q).sum()
                if u and (m & q).sum() / u >= 0.1:
                    return True
    return False


def draw(rgb, polys, c, outline=True):
    o = rgb.copy(); ov = o.copy()
    for pg in polys:
        pts = np.round(pg).astype(np.int32)
        cv2.fillPoly(ov, [pts], c)
    o = cv2.addWeighted(ov, 0.4, o, 0.6, 0)
    for pg in polys if outline else []:
        cv2.polylines(o, [np.round(pg).astype(np.int32)], True, c, max(2, rgb.shape[1] // 300))
    return o


shares = {}
rng = np.random.default_rng(0)
for g in E.GROUPS:
    has = [r for r in rows if any(t == g for t, _ in r["gts"])]
    no = [r for r in rows if not any(t == g for t, _ in r["gts"])]
    hit = lambda r, k: best(r["P"][k], g) >= TH[k][g]
    cases = {"고침": [r for r in has if not hit(r, "R0-a") and hit(r, "S4")],
             "둘다놓침": [r for r in has if not hit(r, "R0-a") and not hit(r, "S4")],
             "나빠짐": [r for r in has if hit(r, "R0-a") and not hit(r, "S4")],
             "새오경보": [r for r in no if not hit(r, "R0-a") and hit(r, "S4")]}
    shares[g] = dict(유형있는사진=len(has), 유형없는사진=len(no),
                     **{k: dict(수=len(v), 비율=round(100 * len(v) / (len(no) if k == "새오경보" else len(has)), 1)) for k, v in cases.items()})
    for r in cases["고침"]:
        d = json.load(open(os.path.join(D, "labels", os.path.splitext(r["fn"])[0] + ".json"), encoding="utf-8"))["images"]
        r["loc_" + g] = loc_ok(r, g, (d["height"], d["width"]))
    ok = sum(r["loc_" + g] for r in cases["고침"])
    shares[g]["고침"]["위치맞음"] = dict(수=ok, 비율=round(100 * ok / max(len(cases["고침"]), 1), 1))
    for case, L in cases.items():
        pick = [L[j] for j in rng.permutation(len(L))[:PER]]
        if not pick:
            continue
        fig, ax = plt.subplots(len(pick), 3, figsize=(13, 3.6 * len(pick)), squeeze=False)
        for i, r in enumerate(pick):
            rgb = cv2.imdecode(np.fromfile(os.path.join(D, "images", r["fn"]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            panels = {"정답": [p for t, ps in r["gts"] if t == g for p in ps]}
            for k in ("R0-a", "S4"):
                panels[k] = [np.array(p[3], np.float32).reshape(-1, 2) for p in r["P"][k] if E.GROUP.get(p[0]) == g and p[1] >= TH[k][g]]
            lab = {"정답": "정답 %s (%d곳)" % (g, len(panels["정답"])) if panels["정답"] else "정답: %s 없음" % g,
                   "R0-a": "처음 모델 R0-a  최고 %.2f (문턱값 0.25)" % best(r["P"]["R0-a"], g),
                   "S4": "S4  최고 %.2f (문턱값 %.3f)%s" % (best(r["P"]["S4"], g), TH["S4"][g],
                                                       {True: " · 위치 맞음", False: " · 위치 다름"}.get(r.get("loc_" + g) if case == "고침" else None, ""))}
            for c, k in enumerate(panels):
                ax[i][c].imshow(draw(rgb, panels[k], COL[k], k == "정답")); ax[i][c].set_title(lab[k], fontsize=10); ax[i][c].axis("off")
        base = shares[g]["유형없는사진"] if case == "새오경보" else shares[g]["유형있는사진"]
        extra = " · 그중 위치 맞음 %.1f%%" % shares[g]["고침"]["위치맞음"]["비율"] if case == "고침" else ""
        fig.suptitle("%s · %s — %d장 중 %d장 (%.1f%%%s), 무작위 %d장   출처: 한국지능정보사회진흥원 AI Hub" % (
            g, case, base, len(L), shares[g][case]["비율"], extra, len(pick)), fontsize=12)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "%s_%s.png" % (g, case)), dpi=100); plt.close(fig)
    print(g, shares[g], flush=True)
json.dump(shares, open(os.path.join(OUT, "shares.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
