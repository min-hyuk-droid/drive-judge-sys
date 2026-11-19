# -*- coding: utf-8 -*-
"""YOLO 파인튜닝 Colab 노트북 생성기."""
import json, io, os

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.splitlines(True)}
C = []

C.append(md(u"""# CarDD 파인튜닝 — 우리 모델 만들기

## 파인튜닝이란

```
빈 모델에서 시작   →  2,816장으로는 '경계를 찾는 법'부터 못 배운다
COCO 학습본에서    →  이미 아는 것 위에 '차량 손상'만 얹는다   ← 이 방식
```

COCO는 일상 사물 80종 11만 장이다. 차량 손상은 본 적이 없지만
**물체의 윤곽을 찾는 능력**은 이미 갖고 있다. 그 위에 얹는다.

논문도 같은 방식이다 — *모든 모델은 COCO 사전학습본을 CarDD에 파인튜닝했다*고 적혀 있다.

## 이 노트북이 하는 일

| | |
|---|---|
| 1 | 공식 zip에서 학습·검증 이미지를 구간 단위로 받아온다 |
| 2 | 라벨과 합쳐 Ultralytics 형식으로 정리한다 |
| 3 | **짧게 돌려 속도를 먼저 잰다** (전체 시간 추정) |
| 4 | 본 학습 |
| 5 | 검증셋으로 성능 확인 |
| 6 | **평가셋은 맨 마지막에 딱 한 번** |

## 시작 전

- `런타임 → 런타임 유형 변경 → GPU`
- 드라이브에 `캡스톤디자인/CarDD_yolo/labels/` (라벨 4,000개) 업로드
"""))

# 1. 환경
C.append(md(u"""## 1. 환경 확인"""))
C.append(code(u'''import torch, subprocess
print("GPU 사용가능:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU  :", p.name)
    print("VRAM :", round(p.total_memory / 1e9, 1), "GB")
else:
    print("!! CPU로는 학습이 사실상 불가능하다. 런타임을 GPU로 바꿀 것.")
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
'''))

C.append(code(u'''!pip install -q ultralytics
import ultralytics; print("ultralytics", ultralytics.__version__)
'''))

C.append(code(u'''from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE = '/content/drive/MyDrive/캡스톤디자인'
ROOT  = '/content/CarDD_yolo'          # 학습은 로컬 디스크에서 (드라이브는 느리다)
print('드라이브 폴더 있음:', os.path.isdir(DRIVE))
'''))

# 2. 데이터
C.append(md(u"""## 2. 이미지 받기

공식 배포본 zip에서 **필요한 구간만** 잘라온다. 5.6GB 전체를 받지 않는다.

zip은 파일마다 저장 위치가 중앙 디렉터리에 적혀 있고, 같은 폴더의 파일들은
대체로 연속으로 붙어 있다. 그 구간만 범위 요청으로 받아 압축을 푼다.

받은 파일은 zip에 기록된 체크섬과 대조해 확인한다."""))

C.append(code(u'''import struct, subprocess, os, sys, zlib, time, re

FILE_ID = "1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx"
TMP = "/content/_chunk.bin"

def fresh_url():
    h = subprocess.run(["curl", "-sL",
        "https://drive.usercontent.google.com/download?id=%s&export=download" % FILE_ID],
        capture_output=True).stdout.decode("utf-8", "replace")
    m = re.search(r'name="uuid" value="([^"]+)"', h)
    if not m: raise SystemExit("uuid 토큰을 못 찾음")
    return ("https://drive.usercontent.google.com/download?id=%s"
            "&export=download&confirm=t&uuid=%s" % (FILE_ID, m.group(1)))

URL = fresh_url()

def grab(a, b, retry=4):
    global URL
    for i in range(retry):
        r = subprocess.run(["curl", "-s", "-r", "%d-%d" % (a, b), URL, "-o", TMP],
                           capture_output=True)
        if r.returncode == 0 and os.path.exists(TMP) and os.path.getsize(TMP) == b - a + 1:
            return open(TMP, "rb").read()
        print("   재시도", i + 1); URL = fresh_url(); time.sleep(2)
    raise SystemExit("구간 %d~%d 실패" % (a, b))

out = subprocess.run(["curl", "-s", "-r", "0-0", "-D", "-", URL, "-o", os.devnull],
                     capture_output=True).stdout.decode("utf-8", "replace")
size = int(re.search(r"bytes\\s+\\d+-\\d+/(\\d+)", out).group(1))
print("zip 전체 %.2f GB" % (size / 1024**3))

tail = grab(size - 66000, size - 1)
j = tail.rfind(b"PK\\x06\\x07")
z64 = struct.unpack("<Q", tail[j+8:j+16])[0]
rec = grab(z64, z64 + 55)
cdsz = struct.unpack("<Q", rec[40:48])[0]; cdoff = struct.unpack("<Q", rec[48:56])[0]
cd = grab(cdoff, cdoff + cdsz - 1)
print("중앙 디렉터리 %.1f MB 읽음" % (cdsz / 1024**2))

ENTRIES = []
p = 0
while p < len(cd) - 4 and cd[p:p+4] == b"PK\\x01\\x02":
    meth = struct.unpack("<H", cd[p+10:p+12])[0]
    crc  = struct.unpack("<I", cd[p+16:p+20])[0]
    csz  = struct.unpack("<I", cd[p+20:p+24])[0]
    usz  = struct.unpack("<I", cd[p+24:p+28])[0]
    nlen = struct.unpack("<H", cd[p+28:p+30])[0]
    elen = struct.unpack("<H", cd[p+30:p+32])[0]
    clen = struct.unpack("<H", cd[p+32:p+34])[0]
    lho  = struct.unpack("<I", cd[p+42:p+46])[0]
    name = cd[p+46:p+46+nlen].decode("utf-8", "replace")
    extra = cd[p+46+nlen:p+46+nlen+elen]
    if 0xFFFFFFFF in (csz, usz, lho):
        q = 0
        while q < len(extra) - 3:
            hid, hsz = struct.unpack("<HH", extra[q:q+4]); off = q + 4
            if hid == 0x0001:
                if usz == 0xFFFFFFFF: usz = struct.unpack("<Q", extra[off:off+8])[0]; off += 8
                if csz == 0xFFFFFFFF: csz = struct.unpack("<Q", extra[off:off+8])[0]; off += 8
                if lho == 0xFFFFFFFF: lho = struct.unpack("<Q", extra[off:off+8])[0]
                break
            q += 4 + hsz
    ENTRIES.append(dict(name=name, off=lho, csz=csz, crc=crc, meth=meth))
    p += 46 + nlen + elen + clen
print("항목", len(ENTRIES))
'''))

C.append(code(u'''def fetch_split(folder, dst, label=""):
    """zip 안의 한 폴더를 통째로 받아 저장한다."""
    ents = sorted([e for e in ENTRIES
                   if e["name"].startswith("CarDD_release/CarDD_COCO/%s/" % folder)
                   and e["name"].lower().endswith(".jpg")], key=lambda e: e["off"])
    if not ents:
        print(folder, "— 항목 없음"); return 0
    os.makedirs(dst, exist_ok=True)
    lo = ents[0]["off"]; hi = ents[-1]["off"] + 30 + 300 + ents[-1]["csz"]
    span = hi - lo
    print("%s  %d개 · %.0f MB" % (folder, len(ents), span / 1024**2))
    t0 = time.time(); buf = bytearray(); cur = lo; CH = 24 * 1024 * 1024
    while cur <= hi:
        end = min(cur + CH - 1, hi)
        buf += grab(cur, end); cur = end + 1
        sys.stdout.write("\\r   %.0f / %.0f MB" % (len(buf)/1024**2, span/1024**2)); sys.stdout.flush()
    print("  (%.0f초)" % (time.time() - t0))
    ok = bad = 0
    for e in ents:
        q = e["off"] - lo
        if bytes(buf[q:q+4]) != b"PK\\x03\\x04": bad += 1; continue
        nl = struct.unpack("<H", buf[q+26:q+28])[0]; el = struct.unpack("<H", buf[q+28:q+30])[0]
        s = q + 30 + nl + el
        raw = bytes(buf[s:s + e["csz"]])
        try: d = raw if e["meth"] == 0 else zlib.decompress(raw, -15)
        except Exception: bad += 1; continue
        if (zlib.crc32(d) & 0xFFFFFFFF) != e["crc"]: bad += 1; continue
        open(os.path.join(dst, os.path.basename(e["name"])), "wb").write(d); ok += 1
    print("   체크섬 일치 %d · 실패 %d" % (ok, bad))
    return ok

for folder, sp in [("train2017", "train"), ("val2017", "val"), ("test2017", "test")]:
    fetch_split(folder, os.path.join(ROOT, "images", sp))
'''))

# 3. 라벨
C.append(md(u"""## 3. 라벨 합치기

라벨은 이미 COCO 형식에서 변환해 두었다(손실 0건, 면적 보존 1.0000배).
드라이브에서 가져온다."""))

C.append(code(u'''import shutil, glob
SRC = os.path.join(DRIVE, 'CarDD_yolo', 'labels')
for sp in ['train', 'val', 'test']:
    d = os.path.join(ROOT, 'labels', sp); os.makedirs(d, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(SRC, sp, '*.txt')):
        shutil.copy2(f, d); n += 1
    print('%-6s 라벨 %d개' % (sp, n))

# dataset.yaml
ORDER = ['dent', 'scratch', 'crack', 'glass shatter', 'lamp broken', 'tire flat']
YML = os.path.join(ROOT, 'dataset.yaml')
with open(YML, 'w', encoding='utf-8') as f:
    f.write('path: %s\\ntrain: images/train\\nval: images/val\\ntest: images/test\\n\\nnames:\\n' % ROOT)
    for i, n in enumerate(ORDER):
        f.write('  %d: %s\\n' % (i, n))
print(open(YML, encoding='utf-8').read())
'''))

C.append(code(u'''# 이미지와 라벨 개수가 맞는지 확인 — 어긋나면 학습이 조용히 잘못된다
EXP = {'train': 2816, 'val': 810, 'test': 374}
ok = True
for sp in ['train', 'val', 'test']:
    ni = len(glob.glob(os.path.join(ROOT, 'images', sp, '*.jpg')))
    nl = len(glob.glob(os.path.join(ROOT, 'labels', sp, '*.txt')))
    mark = 'OK' if (ni == nl == EXP[sp]) else '불일치'
    if mark != 'OK': ok = False
    print('%-6s 이미지 %5d · 라벨 %5d · 논문 %5d   %s' % (sp, ni, nl, EXP[sp], mark))
print()
print('논문 공식 분할과 일치' if ok else '!! 개수가 안 맞는다. 위 단계를 다시 확인할 것.')
'''))

# 4. 속도 측정
C.append(md(u"""## 4. 먼저 속도를 잰다

전체 학습에 몇 시간이 걸릴지 모르고 시작하면 세션이 끊겼을 때 대응이 안 된다.
**3 에폭만 돌려서 에폭당 시간을 재고 전체를 추정한다.**

### 설정값을 이렇게 정한 이유

| 값 | 선택 | 근거 |
|---|---|---|
| `model` | `yolo11s-seg` | 나중에 웹에 올릴 것을 고려. 큰 모델은 추론이 10초 걸린다 |
| `imgsz` | **1024** | crack 중앙값이 1,534화소다. 기본값 640으로 줄이면 면적이 0.41배가 되어 거의 사라진다 |
| `epochs` | 100 | 공개 가중치들이 50~300을 썼다. 중간값에서 시작해 조기종료에 맡긴다 |
| `batch` | -1 | GPU 메모리에 맞춰 자동 결정 |
| `patience` | 20 | 20에폭 동안 나아지지 않으면 멈춘다 |"""))

C.append(code(u'''from ultralytics import YOLO
import time

MODEL = 'yolo11s-seg.pt'
IMGSZ = 1024

m = YOLO(MODEL)
t0 = time.time()
m.train(data=YML, epochs=3, imgsz=IMGSZ, batch=-1, device=0,
        project='/content/runs', name='speedtest', exist_ok=True,
        val=False, plots=False, verbose=True)
el = time.time() - t0
per = el / 3
print()
print('=' * 56)
print('3 에폭 %.0f초 · 에폭당 %.0f초' % (el, per))
for ep in [50, 100, 150]:
    print('   %3d 에폭 -> 약 %.1f 시간' % (ep, per * ep / 3600))
print('=' * 56)
print('Colab 무료 세션은 12시간이 상한이고 그 전에 끊기기도 한다.')
print('추정이 8시간을 넘으면 epochs 를 줄이거나 imgsz 를 낮출 것.')
'''))

# 5. 본 학습
C.append(md(u"""## 5. 본 학습

`resume=True` 로 두면 세션이 끊겨도 마지막 지점부터 이어서 돌릴 수 있다.
결과는 드라이브에 저장해 세션이 사라져도 남게 한다."""))

C.append(code(u'''EPOCHS = 100      # 4단계 추정을 보고 조정할 것

m = YOLO(MODEL)
res = m.train(
    data=YML, epochs=EPOCHS, imgsz=IMGSZ, batch=-1, device=0,
    patience=20,
    project='/content/drive/MyDrive/캡스톤디자인/runs', name='cardd_yolo11s',
    exist_ok=True, save_period=10,     # 10에폭마다 중간 저장 (세션 끊김 대비)
    plots=True, seed=42,
)
print('학습 완료')
print('가중치:', res.save_dir)
'''))

# 6. 검증
C.append(md(u"""## 6. 검증셋으로 확인

**여기서 설정을 조정한다.** 평가셋은 아직 건드리지 않는다."""))

C.append(code(u'''best = os.path.join(str(res.save_dir), 'weights', 'best.pt')
m = YOLO(best)
v = m.val(data=YML, split='val', imgsz=IMGSZ, device=0)

print()
print('%-16s %8s %8s' % ('클래스', 'box mAP50-95', 'mask mAP50-95'))
print('-' * 40)
print('%-16s %8.3f %8.3f' % ('전체', v.box.map, v.seg.map))
for i, n in enumerate(ORDER):
    try:
        print('%-16s %8.3f %8.3f' % (n, v.box.maps[i], v.seg.maps[i]))
    except Exception:
        pass
'''))

# 7. 평가
C.append(md(u"""## 7. 평가셋 — 마지막에 한 번만

**이 셀은 모든 조정이 끝난 뒤에 실행한다.**

374장을 보고 설정을 고치기 시작하면 그때부터 이 숫자는 못 믿는다.
모델이 시험 문제를 미리 본 셈이 되기 때문이다.

논문 DCN+ 의 mask AP 는 전체 57.0 / dent 40.5 / scratch 34.3 / crack 16.6 /
glass shatter 89.6 / lamp broken 70.8 / tire flat 90.0 이다.
구조와 학습 조건이 다르므로 우열 비교가 아니라 **경향 비교**로만 본다."""))

C.append(code(u'''t = m.val(data=YML, split='test', imgsz=IMGSZ, device=0)

PAPER = {'전체': 57.0, 'dent': 40.5, 'scratch': 34.3, 'crack': 16.6,
         'glass shatter': 89.6, 'lamp broken': 70.8, 'tire flat': 90.0}
print()
print('%-16s %10s %10s' % ('클래스', '우리 mask AP', '논문 DCN+'))
print('-' * 40)
print('%-16s %10.1f %10.1f' % ('전체', t.seg.map * 100, PAPER['전체']))
for i, n in enumerate(ORDER):
    try:
        print('%-16s %10.1f %10.1f' % (n, t.seg.maps[i] * 100, PAPER[n]))
    except Exception:
        pass
print()
print('* 구조·학습조건이 달라 우열 비교가 아니다. 클래스별 경향만 본다.')
'''))

C.append(md(u"""## 8. 남기기

가중치와 결과를 드라이브에 저장하고, 되는 설정을 기록한다."""))

C.append(code(u'''import json, shutil, datetime
SAVE = os.path.join(DRIVE, 'runs')
os.makedirs(SAVE, exist_ok=True)

rec = {
    '날짜': datetime.date.today().isoformat(),
    '모델': MODEL, 'imgsz': IMGSZ, 'epochs': EPOCHS,
    'GPU': torch.cuda.get_device_name(0),
    '분할': '논문 공식 (2816/810/374)',
    'val_mask_mAP': float(v.seg.map), 'test_mask_mAP': float(t.seg.map),
    '가중치': str(best),
}
p = os.path.join(SAVE, 'train_record.json')
json.dump(rec, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print(json.dumps(rec, ensure_ascii=False, indent=2))
print()
print('저장:', p)
print('가중치는 이 파일을 웹 백엔드로 옮겨 쓴다:', best)
'''))

C.append(md(u"""---

## 다음에 조정해볼 것

| | 바꿀 것 | 무엇을 보나 |
|---|---|---|
| 1 | `imgsz` 640 / 1024 / 1280 | **작은 손상 성능이 해상도에 얼마나 좌우되나** |
| 2 | `model` 을 `yolo11m-seg` 로 | 모델을 키우면 면적 편향이 줄어드는가 (앞선 측정으로는 안 줄었다) |
| 3 | `epochs` 50 / 100 / 200 | 어디서 더 안 좋아지나 |

**1번이 가장 볼 만하다.** crack 중앙값이 1,534화소라 해상도에 민감할 것으로 보이는데,
실제로 얼마나 차이가 나는지는 재봐야 안다. 결과가 분명하면 보고서에 넣을 축이 된다."""))

nb = {"cells": C,
      "metadata": {"accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CarDD_03_파인튜닝.ipynb")
with io.open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("생성:", out, os.path.getsize(out), "bytes /", len(C), "cells")
