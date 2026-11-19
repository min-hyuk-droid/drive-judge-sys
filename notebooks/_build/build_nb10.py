# -*- coding: utf-8 -*-
"""notebooks/CarDD_10_S4앙상블.ipynb 생성 (S4 판 E2: 시드 · 해상도만 바꾼 S4 두 개 더, 사전등록 docs/analysis/S4앙상블_사전등록.txt)."""
import json, os, sys

sys.stdout.reconfigure(encoding="utf-8")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [
    md(r"""
# S4 판 E2 (S4 두 개 더 학습)

사전등록: `docs/analysis/S4앙상블_사전등록.txt`. 학습 전에 적음.

E2 는 R0-a · R0-b(시드 7) · R1(1024) 세 모델을 합친 것. 같은 짝을 S4 로 만듦 — 데이터 · 설정은 S4 와 같고 출발점과 시드 · 해상도만 다름.

| 실행 | 출발 가중치 | 해상도 · 시드 | 예상 시간 (추정) |
|---|---|---|---|
| **s4b** | R0-b (`cardd_v8s_640_s7.pt`) | 640 · 시드 7 | 약 3.4시간 (S4 와 같음) |
| **s4_1024** | R1 (`cardd_v8s_1024_s42.pt`) | 1024 · 시드 42 | 약 8~9시간 (화소 수 2.56배로 계산) |

공통: CarDD 2,816 + AI Hub 157,547 (S4 와 같은 목록), AdamW lr0 0.0005, 30에폭, 마지막 에폭 가중치.
**s4b 를 먼저.** 런타임을 두 개 띄울 수 있으면 이 노트북을 하나 더 열어 아래 `ONLY` 를 바꿔 동시에 돌려도 됨.

## 준비 (구글 드라이브 `내 드라이브/캡디/`)

- `CarDD_data.zip`, `runs/cardd_v8s_640_s42.pt`: 지난번 그대로
- `aihub_s4.zip`: S4 때 올린 것 그대로
- **`runs/cardd_v8s_640_s7.pt`, `runs/cardd_v8s_1024_s42.pt`**: 없으면 로컬 `캡디/models/` 에서 올릴 것 (아래 셀이 있는지 알려 줌)

`런타임 → 런타임 유형 변경 → GPU` 후 위에서부터 차례로 실행. 세션이 끊기면 처음부터 다시 실행하면 끝난 실행은 건너뛰고 이어서 학습함.

※ AI Hub 데이터: 한국지능정보사회진흥원 「차량 파손 이미지 데이터」(AI Hub) 사업결과. 결과물에 출처를 밝힐 것.
"""),
    code(r"""
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음 — 런타임을 GPU 로 바꿀 것")
"""),
    code(r"""
!pip install -q ultralytics
import ultralytics; print("ultralytics", ultralytics.__version__)
"""),
    code(r"""
from google.colab import drive
drive.mount('/content/drive')
import os, json, zipfile, shutil, zlib
ROOT  = '/content/drive/MyDrive/캡디'
OUT   = ROOT + '/runs'
CARDD = '/content/cardd'
AIHUB = '/content/aihub_s4'
R0A   = OUT + '/cardd_v8s_640_s42.pt'
R0B   = OUT + '/cardd_v8s_640_s7.pt'
R1    = OUT + '/cardd_v8s_1024_s42.pt'
for p in (ROOT + '/CarDD_data.zip', ROOT + '/aihub_s4.zip', R0B, R1):
    print('있음' if os.path.exists(p) else '없음 ← 올려야 함', p)
"""),
    md("## 1. 데이터 풀기 (체크섬 대조) · 라벨 · 학습 목록"),
    code(r"""
def unpack(bundle, dst):
    local = '/content/' + os.path.basename(bundle)
    if not (os.path.exists(local) and os.path.getsize(local) == os.path.getsize(bundle)):
        print('드라이브에서 복사 중 (%.2f GB) ...' % (os.path.getsize(bundle) / 1e9)); shutil.copy(bundle, local)
    os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(local) as z:
        z.extractall(dst); man = json.loads(z.read('manifest.json'))
    bad = 0
    for arc, crc in man.items():
        c = 0
        with open(os.path.join(dst, arc), 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''): c = zlib.crc32(b, c)
        bad += (c & 0xFFFFFFFF) != crc
    print(os.path.basename(bundle), '체크섬: %d개 중 불일치 %d' % (len(man), bad))
    return bad == 0

ok = unpack(ROOT + '/CarDD_data.zip', CARDD) and unpack(ROOT + '/aihub_s4.zip', AIHUB)
print('준비 완료' if ok else '위 메시지 확인')
"""),
    code(r"""
# CarDD 라벨 (CarDD_03 4절과 같은 변환). AI Hub 라벨은 zip 에 들어 있음
import numpy as np
ORDER = ['dent', 'scratch', 'crack', 'glass shatter', 'lamp broken', 'tire flat']
for sp in ('train', 'val'):
    j = json.load(open(os.path.join(CARDD, 'annotations', 'instances_%s2017.json' % sp), encoding='utf-8'))
    cats = {c['id']: c['name'] for c in j['categories']}; cls_of = {cid: ORDER.index(n) for cid, n in cats.items()}
    per = {}
    for a in j['annotations']: per.setdefault(a['image_id'], []).append(a)
    d = os.path.join(CARDD, 'labels', sp); os.makedirs(d, exist_ok=True)
    for im in j['images']:
        W, H = im['width'], im['height']; lines = []
        for a in per.get(im['id'], []):
            seg = max(a['segmentation'], key=len)
            xs = np.clip(np.array(seg[0::2], float) / W, 0, 1); ys = np.clip(np.array(seg[1::2], float) / H, 0, 1)
            lines.append('%d ' % cls_of[a['category_id']] + ' '.join('%.6f %.6f' % t for t in zip(xs, ys)))
        open(os.path.join(d, im['file_name'].replace('.jpg', '.txt')), 'w').write('\n'.join(lines))
    print(sp, '라벨', len(os.listdir(d)))

cardd_train = sorted(f for f in os.listdir(CARDD + '/images/train') if f.endswith('.jpg'))
lists = json.load(open(AIHUB + '/lists.json'))
parts = ['%s/images/train/%s' % (CARDD, f) for f in cardd_train] + ['%s/images/train/%s.jpg' % (AIHUB, s) for s in lists['bal']]
assert all(os.path.exists(p) for p in parts), '없는 사진이 있음'
open('/content/s4.txt', 'w').write('\n'.join(parts) + '\n')
YAML = '/content/s4.yaml'
with open(YAML, 'w', encoding='utf-8') as f:
    f.write('train: /content/s4.txt\nval: %s/images/val\n\nnames:\n' % CARDD)
    for i, n in enumerate(ORDER): f.write('  %d: %s\n' % (i, n))
print('학습 사진', len(parts), '장')
"""),
    md("""
## 2. 학습

한 셀씩 실행합니다. 끝난 실행은 다시 돌려도 건너뜁니다. val은 CarDD val이고 학습 상태 확인용일 뿐, 가중치는 고르지 않고 마지막 에폭을 씁니다.
"""),
    code(r"""
from ultralytics import YOLO

def run(name, yaml, start, imgsz=640, seed=42, batch=13):
    run_dir = os.path.join(OUT, name); last = os.path.join(run_dir, 'weights', 'last.pt')
    final = os.path.join(OUT, 'cardd_%s_last.pt' % name)
    if os.path.exists(final):
        print('이미 끝남:', final); return
    if os.path.exists(last):
        print('저장된 지점에서 이어서 학습'); YOLO(last).train(resume=True)
    else:
        YOLO(start).train(data=yaml, imgsz=imgsz, epochs=30, batch=batch, seed=seed, deterministic=True,
                        optimizer='AdamW', lr0=0.0005, patience=100, save_period=-1,
                        project=OUT, name=name, exist_ok=True, plots=True)
    shutil.copy2(last, final); print('저장:', final)
"""),
    md("""
batch: 640 은 S4 와 같은 13. 1024 는 GPU 메모리가 40GB 이상(A100 등)이면 13, 아니면 6 (메모리 부족 방지, S4 와 다른 점으로 기록).
"""),
    code(r"""
ONLY = None          # 둘 다 차례로. 런타임 두 개로 나눠 돌릴 때는 한쪽에 's4b', 다른 쪽에 's4_1024'
mem = torch.cuda.get_device_properties(0).total_memory / 1e9
B1024 = 13 if mem >= 39 else 6
print('GPU 메모리 %.0f GB → 1024 batch %d' % (mem, B1024))
if ONLY in (None, 's4b'):
    run('s4b', YAML, R0B, imgsz=640, seed=7, batch=13)
if ONLY in (None, 's4_1024'):
    run('s4_1024', YAML, R1, imgsz=1024, seed=42, batch=B1024)
"""),
    md(r"""
## 3. 끝나면

드라이브 `캡디/runs/` 의 파일을 내려받아 로컬 `캡디/models/` 에 넣습니다.

- `cardd_s4b_last.pt`
- `cardd_s4_1024_last.pt` (끝났으면)

평가는 로컬에서 S4 앙상블 사전등록대로 잽니다 (검증 6,000장 + CarDD val. 검사 절반은 이미 한 번 썼으므로 쓰지 않음).
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "CarDD_10_S4앙상블.ipynb")
json.dump(nb, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        compile("".join(c["source"]).replace("!pip", "#pip"), "c%d" % i, "exec")
print("문법 OK, 셀", len(cells))
