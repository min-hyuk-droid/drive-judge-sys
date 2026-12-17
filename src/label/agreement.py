# -*- coding: utf-8 -*-
"""덴트 깊이 라벨 — 두 라벨러의 공통 200개 일치도 (라벨 자체의 노이즈)

사용  python src/label/agreement.py <이름1> <이름2>
출력  일치율 · 코헨 카파 (전체 4범주 / '판별 불가' 뺀 3범주) · 혼동표
읽는 법  카파 0.6 미만이면 범주 정의가 흔들리는 것 → 분류기 전에 가이드부터 고친다.
         분류기 정확도는 이 일치도를 넘기 어렵다 (사람끼리도 갈리는 만큼은 정답이 아님).
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import *  # noqa: F401,F403,E402

a_name, b_name = sys.argv[1], sys.argv[2]
LD = os.path.join(DATA, "labels")
items = json.load(open(os.path.join(LD, "dent_items.json"), encoding="utf-8"))
A = json.load(open(os.path.join(LD, "dent_depth_%s.json" % a_name), encoding="utf-8"))
B = json.load(open(os.path.join(LD, "dent_depth_%s.json" % b_name), encoding="utf-8"))
common = [it["key"] for it in items if it["who"] == "공통"]
both = [k for k in common if k in A and k in B]
NAMES = {"1": "멀쩡", "2": "층노출", "3": "찢어짐", "0": "불가"}


def kappa(x, y, cats):
    x, y = np.array(x), np.array(y)
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


print("공통 %d개 중 둘 다 라벨한 것 %d개" % (len(common), len(both)))
if not both:
    sys.exit()
k4, p4 = kappa([A[k] for k in both], [B[k] for k in both], list(NAMES))
sub = [k for k in both if A[k] != "0" and B[k] != "0"]
k3, p3 = kappa([A[k] for k in sub], [B[k] for k in sub], ["1", "2", "3"])
print("4범주  일치 %.1f%% · 카파 %.2f" % (p4 * 100, k4))
print("3범주 (둘 다 '불가' 아님, %d개)  일치 %.1f%% · 카파 %.2f" % (len(sub), p3 * 100, k3))
print("\n혼동표 (행 %s, 열 %s)" % (a_name, b_name))
print("        " + "".join("%8s" % NAMES[c] for c in NAMES))
for r in NAMES:
    print("%8s" % NAMES[r] + "".join("%8d" % sum(1 for k in both if A[k] == r and B[k] == c) for c in NAMES))
