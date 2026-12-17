# -*- coding: utf-8 -*-
"""로컬 data/ 를 CarDD 공식 배포본(zip)과 전수 대조한다.

zip 중앙 디렉터리에 적힌 CRC32 · 크기와 로컬 파일을 하나하나 비교한다.
  - 공식 배포본 폴더 구성 (전수)
  - data/annotations 의 어노테이션 3개 + image_info.xlsx
  - data/{train,val,test}2017 의 이미지 전부

사용: python src/data/verify_zip.py
"""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import ANN, IMAGES  # noqa: E402
import cardd_zip  # noqa: E402

ents = cardd_zip.central_directory()
entries = {e["name"]: e for e in ents}
print("공식 zip 항목 %d개\n" % len(entries))

print("=" * 70)
print("공식 배포본 구성 (전수)")
print("=" * 70)
top = collections.Counter()
for n in entries:
    if n.endswith("/"):
        continue
    parts = n.split("/")
    top["/".join(parts[:3]) if len(parts) >= 3 else "/".join(parts[:2])] += 1
for k, v in sorted(top.items()):
    print("  %-52s %6d" % (k, v))
print("  %-52s %6d" % ("합계(폴더 제외)", sum(top.values())))

print()
print("=" * 70)
print("로컬 data/ vs 공식본 — CRC32 · 크기 대조")
print("=" * 70)
targets = []
for f in ["instances_train2017.json", "instances_val2017.json",
          "instances_test2017.json", "image_info.xlsx"]:
    targets.append(("annotations", "CarDD_release/CarDD_COCO/annotations/" + f, os.path.join(ANN, f)))
for sp, d in IMAGES.items():
    zp = "CarDD_release/CarDD_COCO/%s2017/" % sp
    expected = [n for n in entries if n.startswith(zp) and n.lower().endswith(".jpg")]
    for n in expected:
        targets.append(("%s2017" % sp, n, os.path.join(d, os.path.basename(n))))

stat = collections.defaultdict(collections.Counter)
bad = []
for grp, zname, local in targets:
    if not os.path.exists(local):
        stat[grp]["없음"] += 1; continue
    e = entries[zname]
    same = cardd_zip.crc32_file(local) == e["crc"] and os.path.getsize(local) == e["usz"]
    stat[grp]["일치" if same else "불일치"] += 1
    if not same:
        bad.append(local)

print("  %-14s %8s %8s %8s %8s" % ("", "공식본", "일치", "불일치", "로컬 없음"))
for grp in ["annotations", "train2017", "val2017", "test2017"]:
    s = stat[grp]
    print("  %-14s %8d %8d %8d %8d" % (grp, sum(s.values()), s["일치"], s["불일치"], s["없음"]))
for b in bad[:10]:
    print("  불일치:", b)
print()
tot = sum(sum(s.values()) for s in stat.values())
okn = sum(s["일치"] for s in stat.values())
print("  => %d / %d 개가 공식본과 바이트 단위로 같다" % (okn, tot))
if any(s["없음"] for s in stat.values()):
    print("     로컬에 없는 분할은 python src/data/fetch_split.py <split> 로 받는다")
