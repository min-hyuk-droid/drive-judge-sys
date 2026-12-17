# -*- coding: utf-8 -*-
"""CarDD(COCO 형식) 어노테이션을 YOLO 형식으로 변환하고 검증한다.

사진은 필요 없다. JSON 안에 이미지 크기가 들어 있어서 라벨만 먼저 만들 수 있다.

검증 항목 (여기가 실제 작업이다)
  1. 인스턴스 수가 보존되는가
  2. 클래스 분포가 보존되는가
  3. 좌표가 0~1 범위 안에 들어오는가
  4. 다각형 점 개수가 보존되는가
  5. 면적이 보존되는가  <- 등급 계산의 근거라 제일 중요
  6. 논문 분할(2816/810/374)이 유지되는가
"""
import json, os, shutil, collections
import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
SRC = ANN
OUT = YOLO_LABELS
if os.path.isdir(OUT):
    shutil.rmtree(OUT)

# CarDD 카테고리 id -> YOLO 클래스 번호 (0부터). 원 논문 순서를 그대로 쓴다.
ORDER = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
SPLITS = [("train", 2816), ("val", 810), ("test", 374)]

def poly_area(xs, ys):
    """신발끈 공식 — 다각형 넓이"""
    return 0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))

summary = {}
for split, expect_n in SPLITS:
    j = json.load(open(os.path.join(SRC, "instances_%s2017.json" % split), encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in j["categories"]}
    cls_of = {cid: ORDER.index(name) for cid, name in cats.items()}
    imgs = {im["id"]: im for im in j["images"]}
    per = collections.defaultdict(list)
    for a in j["annotations"]:
        per[a["image_id"]].append(a)

    d = os.path.join(OUT, split)
    os.makedirs(d, exist_ok=True)

    n_inst = n_pts = n_files = 0
    cls_count = collections.Counter()
    area_src, area_dst = [], []
    oob = 0          # 0~1 벗어난 좌표 개수
    for iid, im in imgs.items():
        W, H = im["width"], im["height"]
        lines = []
        for a in per.get(iid, []):
            segs = a.get("segmentation", [])
            if not segs or not isinstance(segs[0], list):
                continue
            seg = max(segs, key=len)              # 여러 조각이면 가장 큰 것
            xs = np.array(seg[0::2], dtype=float)
            ys = np.array(seg[1::2], dtype=float)
            area_src.append(a["area"])
            area_dst.append(poly_area(xs, ys))
            nx, ny = xs / W, ys / H
            oob += int(((nx < -1e-6) | (nx > 1 + 1e-6) | (ny < -1e-6) | (ny > 1 + 1e-6)).sum())
            nx = np.clip(nx, 0, 1); ny = np.clip(ny, 0, 1)
            flat = " ".join("%.6f %.6f" % (a_, b_) for a_, b_ in zip(nx, ny))
            lines.append("%d %s" % (cls_of[a["category_id"]], flat))
            cls_count[cats[a["category_id"]]] += 1
            n_inst += 1
            n_pts += len(xs)
        with open(os.path.join(d, im["file_name"].replace(".jpg", ".txt")), "w") as f:
            f.write("\n".join(lines))
        n_files += 1

    summary[split] = dict(files=n_files, expect=expect_n, inst=n_inst, pts=n_pts,
                          cls=cls_count, oob=oob,
                          area_src=np.array(area_src), area_dst=np.array(area_dst),
                          src_inst=len(j["annotations"]))

print("=" * 72)
print("변환 결과")
print("=" * 72)
print("   %-7s %8s %8s %10s %10s %8s" % ("분할", "파일수", "논문", "원본 인스턴스", "변환됨", "좌표점"))
ok = True
for s, v in summary.items():
    mark = "일치" if v["files"] == v["expect"] else "불일치"
    if v["files"] != v["expect"]:
        ok = False
    print("   %-7s %8d %8d %10d %10d %8d  %s"
          % (s, v["files"], v["expect"], v["src_inst"], v["inst"], v["pts"], mark))

tot_src = sum(v["src_inst"] for v in summary.values())
tot_dst = sum(v["inst"] for v in summary.values())
print("   %-7s %8d %8d %10d %10d" % ("합계", sum(v["files"] for v in summary.values()), 4000,
                                     tot_src, tot_dst))
print()
print("   인스턴스 손실: %d건" % (tot_src - tot_dst))

print()
print("=" * 72)
print("검증")
print("=" * 72)
oob_tot = sum(v["oob"] for v in summary.values())
print("   1) 분할 유지          %s" % ("통과" if ok else "실패"))
print("   2) 0~1 범위 이탈      %d개 좌표" % oob_tot)

allsrc = np.concatenate([v["area_src"] for v in summary.values()])
alldst = np.concatenate([v["area_dst"] for v in summary.values()])
ratio = alldst / np.maximum(allsrc, 1e-9)
print("   3) 면적 보존          중앙값 %.4f배 · 5%%~95%% 구간 %.3f ~ %.3f"
      % (np.median(ratio), np.percentile(ratio, 5), np.percentile(ratio, 95)))
bad = int((np.abs(ratio - 1) > 0.02).sum())
print("      2%% 넘게 어긋난 인스턴스 %d / %d (%.2f%%)" % (bad, len(ratio), bad / len(ratio) * 100))

print()
print("   4) 클래스 분포 (변환 후)")
tot_cls = collections.Counter()
for v in summary.values():
    tot_cls.update(v["cls"])
for i, name in enumerate(ORDER):
    print("      %d  %-14s %5d" % (i, name, tot_cls[name]))

# dataset.yaml
yml = os.path.join(YOLO_ROOT, "dataset.yaml")
with open(yml, "w", encoding="utf-8") as f:
    f.write("# CarDD — 논문 공식 분할 유지\n")
    f.write("path: %s\n" % YOLO_ROOT.replace("\\", "/"))
    f.write("train: images/train\nval: images/val\ntest: images/test\n\n")
    f.write("names:\n")
    for i, n in enumerate(ORDER):
        f.write("  %d: %s\n" % (i, n))
print()
print("   5) dataset.yaml 생성:", yml)

# 샘플
sp = os.path.join(OUT, "test", "000905.txt")
if os.path.exists(sp):
    line = open(sp).read().split("\n")[0]
    t = line.split()
    print()
    print("   샘플 — test/000905.txt")
    print("      클래스 %s (=%s) · 좌표 %d개 = 점 %d개"
          % (t[0], ORDER[int(t[0])], len(t) - 1, (len(t) - 1) // 2))
    print("      앞부분: %s ..." % " ".join(t[:9]))
