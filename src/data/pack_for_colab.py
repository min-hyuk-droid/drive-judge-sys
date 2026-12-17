# -*- coding: utf-8 -*-
"""Colab 학습용 데이터 묶음을 만든다 -> data/drive_upload/CarDD_data.zip

공식 zip 은 저자의 구글 드라이브에 있어서, 받는 사람이 몰리면 'Quota exceeded' 로 막힌다.
그때는 이 묶음을 본인 드라이브에 한 번 올리고 Colab 이 거기서 읽는다.

들어가는 것
  annotations/instances_{train,val,test}2017.json
  images/{train,val,test}/*.jpg        (data/<split>2017 — verify_zip.py 로 공식본과 대조를 마친 파일)
  manifest.json                        파일별 CRC32. Colab 이 풀 때 이것과 다시 대조한다

jpg 는 이미 압축된 형식이라 무압축(STORED)으로 담는다.
"""
import os, sys, json, zlib, zipfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import ANN, IMAGES, DATA  # noqa: E402

EXPECT = {"train": 2816, "val": 810, "test": 374}
OUT_DIR = os.path.join(DATA, "drive_upload")
OUT = os.path.join(OUT_DIR, "CarDD_data.zip")
os.makedirs(OUT_DIR, exist_ok=True)


def crc_of(p):
    c = 0
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


items = [(os.path.join(ANN, "instances_%s2017.json" % sp), "annotations/instances_%s2017.json" % sp)
         for sp in EXPECT]
for sp, n in EXPECT.items():
    fs = sorted(f for f in os.listdir(IMAGES[sp]) if f.lower().endswith(".jpg"))
    if len(fs) != n:
        sys.exit("멈춤 — %s 이미지 %d장 (논문 %d). 먼저 fetch_split.py / verify_zip.py" % (sp, len(fs), n))
    items += [(os.path.join(IMAGES[sp], f), "images/%s/%s" % (sp, f)) for f in fs]

t0 = time.time(); manifest = {}
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for k, (src, arc) in enumerate(items, 1):
        manifest[arc] = crc_of(src)
        z.write(src, arc)
        if k % 500 == 0:
            print("  %d / %d (%.0f초)" % (k, len(items), time.time() - t0))
    z.writestr("manifest.json", json.dumps(manifest, indent=0))

# 다 쓴 zip 을 다시 열어 대조
bad = 0
with zipfile.ZipFile(OUT) as z:
    for info in z.infolist():
        if info.filename in manifest and info.CRC != manifest[info.filename]:
            bad += 1
print("파일 %d개 · 불일치 %d · %.2f GB -> %s" % (len(manifest), bad, os.path.getsize(OUT) / 1e9, OUT))
