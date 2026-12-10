# -*- coding: utf-8 -*-
"""통일 평가 표 — 모든 후보를 같은 지표로 한 표에 (docs/analysis/R9_M1b_통일평가_사전등록.txt).

1층 mask AP (judge_size.py 결과) · 2층 찾기율·마스크 정확도·오탐 (small_metrics.py 결과)
사용: python src/analysis/unified_table.py   → results/experiments/unified_val_table.txt
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

BASE = "cache_val_640_cardd_v8s_640_s42"
CANDS = [("해상도 1024", "cache_val_1024_cardd_v8s_1024_s42"),
         ("multi-scale", "cache_val_640_cardd_v8s_640_s42_ms05"),
         ("v8m", "cache_val_640_cardd_v8m_640_s42"),
         ("focal", "cache_val_640_cardd_v8s_640_s42_focal"),
         ("E2", "cache_val_ens_E2"),
         ("C1", "cache_val_640_cardd_v8s_640_s42_cl"),
         ("P2", "cache_val_640_cardd_v8s_p2_640_s42"),
         ("C2", "cache_val_640_cardd_v8s_640_s42_cl2"),
         ("R0-a+M1-b", "cache_val_640_cardd_v8s_640_s42_m1b"),
         ("E2+M1-b", "cache_val_ens_E2_m1b"),
         ("M2", "cache_val_640_cardd_v8s_640_s42_m2"),
         ("M2-CL", "cache_val_640_cardd_v8s_640_s42_m2cl"),
         ("M2-AC", "cache_val_640_cardd_v8s_640_s42_m2ac"),
         ("R9 (Crop 학습)", "cache_val_640_cardd_v8s_640_s42_r9"),
         ("R9+M1-b", "cache_val_640_cardd_v8s_640_s42_r9_m1b")]
R9_JS = "judge_size_%s__cache_val_640_cardd_v8s_640_s42_r9__cache_val_640_cardd_v8s_640_s42_r9_m1b__cache_val_ens_E2_m1b.json" % BASE


def load(p):
    return json.load(open(os.path.join(RESULTS_EXP, p), encoding="utf-8"))


def judge(k):
    p = "judge_size_%s__%s.json" % (BASE, k)
    if os.path.exists(os.path.join(RESULTS_EXP, p)):
        return load(p)[k]
    return load(R9_JS)[k]


def cell(d):
    v = d["verdict"]
    m = " ✔" if ("개선" in v and "아님" not in v) else (" ✘" if "악화" in v else (" (오탐↑)" if "아님" in v else ""))
    return "%.1f (%+.1f)%s" % (d["cand"], d["diff"], m)


sm = load("small_metrics_val_unified.json"); sm.update(load("small_metrics_val_r9.json"))
b = judge(CANDS[0][1]); s0 = sm[CANDS[0][1]]
L = ["val 통일 표 — 기준 R0-a, 판정 폭 = max(학습 노이즈 |R0-a−R0-b|, 짝지은 부트스트랩 2σ)  ✔ 개선 · ✘ 악화",
     "R0-a   AP 전체 %.1f · AP <128² %.1f · AP <64² %.1f · AP 64²~128² %.1f | 찾기율 <128² %.1f · 마스크 <128² %.1f · 오탐/장 %.2f"
     % (b["전체"]["base"], b["<128²"]["base"], b["<64²"]["base"], b["64²~128²"]["base"],
        s0["찾기율 <128²"]["base"], s0["마스크 <128²"]["base"], s0["오탐/장"]["base"]), "",
     "\t".join(["후보", "AP 전체", "AP <128²", "AP <64²", "AP 64²~128²", "찾기율 <128²", "마스크 <128²", "오탐/장"])]
for n, k in CANDS:
    a = judge(k); s = sm[k]
    L.append("\t".join([n, cell(a["전체"]), cell(a["<128²"]), cell(a["<64²"]), cell(a["64²~128²"]),
                        cell(s["찾기율 <128²"]), cell(s["마스크 <128²"]), "%.2f" % s["오탐/장"]["cand"]]))
txt = "\n".join(L); print(txt)
open(os.path.join(RESULTS_EXP, "unified_val_table.txt"), "w", encoding="utf-8").write(txt)
