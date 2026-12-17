# -*- coding: utf-8 -*-
"""data/aihub_part 폴더를 코랩용 zip 으로 묶기만 함 (make_aihub_part.py 마지막 단계만 다시 실행)
manifest.json 에 있는 파일이 전부 있는지 먼저 확인하고, zip 안 경로는 폴더 이름 없이 바로 images/ · labels/ ... 로 둠.
사용  python -I src/data/zip_aihub_part.py
"""
import json, os, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import DATA  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SRC = os.path.join(DATA, "aihub_part")
ZP = os.path.join(DATA, "aihub_part.zip")
man = json.load(open(os.path.join(SRC, "manifest.json")))
miss = [k for k in man if not os.path.exists(os.path.join(SRC, k))]
assert not miss, "빠진 파일 %d개 (예: %s)" % (len(miss), miss[:3])
tmp = ZP + ".part"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for k, rel in enumerate(list(man) + ["lists.json", "manifest.json", "data.yaml"]):
        z.write(os.path.join(SRC, rel), rel)
        if k % 20000 == 0:
            print("  %d/%d" % (k, len(man) + 3), flush=True)
if os.path.exists(ZP):
    os.remove(ZP)
os.replace(tmp, ZP)
print("저장:", ZP, "%.2f GB" % (os.path.getsize(ZP) / 1e9))
