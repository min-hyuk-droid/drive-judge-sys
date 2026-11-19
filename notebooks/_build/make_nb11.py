# -*- coding: utf-8 -*-
"""코랩 노트북 CarDD_11_부위모델.ipynb 생성 (부위 분할 학습, 사전등록 docs/analysis/부위모델_사전등록.txt)"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "CarDD_11_부위모델.ipynb")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


cells = [
    md("""
# 부위(부품) 분할 모델 학습

사전등록: `docs/analysis/부위모델_사전등록.txt`. 손상이 차의 어느 부위(범퍼, 휀더, 도어, 램프 등)에 있는지 알아내기 위한 모델입니다.

| 항목 | 값 |
|---|---|
| 데이터 | AI Hub 부품 라벨 세트, 차마다 1장, 학습 67,098장 (검출기 검증·검사 차는 뺌) |
| 모델 | YOLOv8s-seg, COCO 사전학습(`yolov8s-seg.pt`)에서 출발, 640, 30에폭 |
| 고르기 | 마지막 에폭 (val 은 학습 상태 확인용) |

## 준비 (구글 드라이브 `내 드라이브/캡디/`)

- **`aihub_part.zip`**: 새로 올릴 것 (로컬 `캡디/data/aihub_part.zip`)

`런타임 → 런타임 유형 변경 → GPU` 로 바꾸고 위에서부터 차례로 실행합니다. 세션이 끊기면 처음부터 다시 실행하면 끝난 단계는 건너뛰고 이어서 학습합니다.

※ AI Hub 데이터: 한국지능정보사회진흥원 「차량 파손 이미지 데이터」(AI Hub).
"""),
    code("""
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음 — 런타임을 GPU 로 바꿀 것")
"""),
    code("""
!pip install -q ultralytics
import ultralytics; print("ultralytics", ultralytics.__version__)
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
import os, json, zipfile, shutil, zlib
ROOT = '/content/drive/MyDrive/캡디'
OUT  = ROOT + '/runs'
PART = '/content/aihub_part'
os.makedirs(OUT, exist_ok=True)
print('있음' if os.path.exists(ROOT + '/aihub_part.zip') else '없음 ← 올려야 함', ROOT + '/aihub_part.zip')
"""),
    md("## 1. 데이터 풀기 (체크섬 대조)"),
    code("""
def unpack(bundle, dst):
    local = '/content/' + os.path.basename(bundle)
    if not (os.path.exists(local) and os.path.getsize(local) == os.path.getsize(bundle)):
        print('드라이브에서 복사 중 (%.2f GB) ...' % (os.path.getsize(bundle) / 1e9)); shutil.copy(bundle, local)
    os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(local) as z:
        names = z.namelist()
        mf = [n for n in names if n.endswith('manifest.json')]
        assert mf, 'zip 안에 manifest.json 이 없음 — 로컬에서 make_aihub_part.py 로 만든 zip 을 올려야 함'
        pre = mf[0][:-len('manifest.json')]          # 폴더째 압축했으면 'aihub_part/' 같은 앞부분이 붙음
        z.extractall(dst); man = json.loads(z.read(mf[0]))
    base = os.path.join(dst, pre.rstrip('/')) if pre else dst
    bad = miss = 0
    for arc, crc in man.items():
        p = os.path.join(base, arc)
        if not os.path.exists(p):
            miss += 1; continue
        c = 0
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''): c = zlib.crc32(b, c)
        bad += (c & 0xFFFFFFFF) != crc
    print(os.path.basename(bundle), '체크섬: %d개 중 불일치 %d · 빠짐 %d' % (len(man), bad, miss))
    return base, bad == 0 and miss == 0

PART, ok = unpack(ROOT + '/aihub_part.zip', PART)
lists = json.load(open(PART + '/lists.json', encoding='utf-8'))
open(PART + '/data.yaml', 'w', encoding='utf-8').write(
    'path: %s\\ntrain: images/train\\nval: images/val\\n\\nnames:\\n' % PART + ''.join('  %d: %s\\n' % (i, n) for i, n in enumerate(lists['names'])))
print('준비 완료' if ok else '위 메시지 확인 (빠진 파일이 있으면 학습하지 말 것)', '| 클래스', lists['names'], '| 사진', {k: len(v) for k, v in lists['pick'].items()})
"""),
    md("""
## 2. 학습

끝난 실행은 다시 돌려도 건너뜁니다. 가중치는 마지막 에폭을 씁니다.
"""),
    code("""
from ultralytics import YOLO

def run(name, seed=42):
    run_dir = os.path.join(OUT, name); last = os.path.join(run_dir, 'weights', 'last.pt')
    final = os.path.join(OUT, '%s_last.pt' % name)
    if os.path.exists(final):
        print('이미 끝남:', final); return
    if os.path.exists(last):
        print('저장된 지점에서 이어서 학습'); YOLO(last).train(resume=True)
    else:
        YOLO('yolov8s-seg.pt').train(data=PART + '/data.yaml', imgsz=640, epochs=30, batch=16, seed=seed, deterministic=True,
                                     optimizer='AdamW', lr0=0.001, patience=100, save_period=-1,
                                     project=OUT, name=name, exist_ok=True, plots=True)
    shutil.copy2(last, final); print('저장:', final)
"""),
    code("run('aihubpart_v8s_640')"),
    md("""
### 시드 노이즈 측정 (11/18 추가)

검사 결과 묶음 정확도 90.5% 가 합격선 90% 와 2%p 안이라, 사전등록대로 시드만 바꿔 한 번 더 학습합니다. 위 셀은 '이미 끝남' 으로 건너뜁니다.
"""),
    code("run('aihubpart_v8s_640_s7', seed=7)"),
    md("""
## 3. 끝나면

드라이브 `캡디/runs/` 의 파일을 내려받아 로컬 `캡디/models/` 에 넣습니다.

- `aihubpart_v8s_640_last.pt`
- `aihubpart_v8s_640_s7_last.pt` (시드 노이즈용)

평가는 로컬에서 `python -I src/analysis/part_eval.py` 로 잽니다 (검사 차 5%, 손상 → 부위 정확도).
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장", OUT)
