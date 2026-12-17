# -*- coding: utf-8 -*-
"""추론 시험에 쓸 테스트 이미지 선별.

무작위로 뽑지 않는다. 논문이 지목한 어려운 클래스(dent·scratch·crack)와
쉬운 클래스(glass shatter·tire flat·lamp broken)를 모두 포함하고,
손상이 섞인 사진과 인스턴스가 많은 사진을 일부러 넣는다.
"""
import json, collections, os

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403  저장소 기준 경로 (src/paths.py)
j = json.load(open(os.path.join(ANN, "instances_test2017.json"), encoding="utf-8"))
cats = {c["id"]: c["name"] for c in j["categories"]}
imgs = {im["id"]: im for im in j["images"]}
per = collections.defaultdict(list)
for a in j["annotations"]:
    per[a["image_id"]].append(a)

print("테스트셋 %d장 · %d 인스턴스" % (len(imgs), len(j["annotations"])))
cnt = collections.Counter(cats[a["category_id"]] for a in j["annotations"])
for k, v in cnt.most_common():
    print("   %-14s %4d" % (k, v))

picks = {}
def add(tag, ids, k):
    for i in ids[:k]:
        picks.setdefault(i, []).append(tag)

def with_(c, only=False):
    out = []
    for i, anns in per.items():
        names = {cats[a["category_id"]] for a in anns}
        if (names == {c}) if only else (c in names):
            out.append(i)
    return sorted(out)

add("crack단독",   with_("crack", True), 5)
add("scratch단독", with_("scratch", True), 4)
add("dent단독",    with_("dent", True), 4)
add("glass단독",   with_("glass shatter", True), 3)
add("tire·lamp",   sorted(set(with_("tire flat", True)) | set(with_("lamp broken", True))), 4)
add("3종혼합",     sorted([i for i, a in per.items()
                          if len({cats[x["category_id"]] for x in a}) >= 3]), 5)
add("인스턴스多",  sorted(per, key=lambda i: -len(per[i])), 5)

rows = []
for i, tags in picks.items():
    im, anns = imgs[i], per[i]
    names = collections.Counter(cats[a["category_id"]] for a in anns)
    rows.append((im["file_name"], im["width"], im["height"], len(anns),
                 dict(names), ",".join(tags)))
rows.sort()

print("\n선별 %d장" % len(rows))
for r in rows:
    print("  %-14s %4dx%-4d n=%-2d %-46s [%s]"
          % (r[0], r[1], r[2], r[3], str(r[4])[:44], r[5]))

with open(os.path.join(RESULTS_SAMPLE, "pick_list.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(r[0] for r in rows))
print("\n-> pick_list.txt (%d장)" % len(rows))
