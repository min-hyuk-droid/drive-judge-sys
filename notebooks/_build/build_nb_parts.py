# -*- coding: utf-8 -*-
"""부품 분할 학습 노트북 생성기 — notebooks/CarDD_04_부품분할.ipynb

왜   손상 정도를 '사진 대비 면적' 으로 재면 촬영 거리에 따라 달라진다. 손상이 부품(문·범퍼 등)의
     몇 % 인지로 재면 거리와 무관하다. 그 전에 부품을 인식하는 모델이 필요하다.
데이터  Ultralytics Carparts-seg (3,833장, 부품 23종, CC BY 4.0 — 원작 Gianmarco Russo, Roboflow 'car-seg').
판정    노트북에서는 학습만 한다. CarDD 위에서 부품이 잡히는지는 로컬에서 잰다
        (docs/analysis/부품분할_사전등록.txt).
"""
import json, os

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.splitlines(True)}
C = []
C.append(md(u"""# 부품 분할 학습 — 손상 정도를 부품 대비 비율로 재기 위한 준비

## 왜

손상 정도를 **사진 대비 면적**으로 재면 가까이서 찍을수록 커진다. 손상이 **부품의 몇 %** 인지로 재면
손상과 부품이 같은 비율로 커지고 작아지므로 촬영 거리와 상관없다. 수리비도 부품 단위로 매겨진다.

## 데이터

Ultralytics **Carparts-seg** — 3,833장 (train 3,156 · val 401 · test 276), 부품 23종.
라이선스 CC BY 4.0 (원작: Gianmarco Russo, Roboflow "car-seg"). 학습 코드가 자동으로 받는다 (약 133MB).

## 실행 계획 (실행 전에 정함)

| 실행 | 설정 | 목적 |
|---|---|---|
| **P0** | YOLOv8s-seg · 640 · 100 에폭 · seed 42 · 기본 증강 | 기본 부품 모델 |
| **P1** | P0 + 확대 증강 강화 (`scale=0.9`) | CarDD 처럼 가까이 찍은 사진 대응 — Carparts-seg 는 차 전체 사진 위주 |

CarDD 평가는 여기서 하지 않는다. 가중치를 로컬 `models/` 로 옮겨 평가한다.

## 시작 전
- `런타임 → 런타임 유형 변경 → GPU`
- 결과는 드라이브 `내 드라이브/캡디/runs/` 에 저장된다. 끊기면 같은 셀을 다시 실행하면 이어서 학습한다.
"""))
C.append(md(u"## 1. 환경"))
C.append(code(u'''import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음 — 런타임을 GPU 로 바꿀 것")'''))
C.append(code(u'''!pip install -q ultralytics'''))
C.append(code(u'''from google.colab import drive
drive.mount('/content/drive')
import os
OUT = '/content/drive/MyDrive/캡디/runs'      # 학습 결과 (드라이브 — 세션이 끊겨도 남음)
os.makedirs(OUT, exist_ok=True)'''))
C.append(md(u"## 2. 학습 함수 (끊기면 이어서)"))
C.append(code(u'''from ultralytics import YOLO

def train_parts(name, **extra):
    last = os.path.join(OUT, name, "weights", "last.pt")
    if os.path.exists(last):
        print("이어서 학습:", last)
        return YOLO(last).train(resume=True)
    m = YOLO("yolov8s-seg.pt")          # COCO 사전학습에서 출발
    return m.train(data="carparts-seg.yaml", imgsz=640, epochs=100, batch=16, seed=42,
                   deterministic=True, project=OUT, name=name, exist_ok=True,
                   save_period=-1, plots=True, **extra)'''))
C.append(md(u"## 3. P0 — 기본 설정"))
C.append(code(u'''train_parts("parts_v8s_640_s42")'''))
C.append(md(u"## 4. P1 — 확대 증강 강화 (가까이 찍은 사진 대응)"))
C.append(code(u'''train_parts("parts_v8s_640_s42_zoom", scale=0.9)'''))
C.append(md(u"""## 5. 가중치 정리

드라이브 `캡디/runs/<이름>/weights/best.pt` 를 내려받아 로컬 `models/` 에 아래 이름으로 넣는다.

| 실행 | 로컬 파일 이름 |
|---|---|
| P0 | `models/parts_v8s_640_s42.pt` |
| P1 | `models/parts_v8s_640_s42_zoom.pt` |
"""))
C.append(code(u'''import shutil
for n in ["parts_v8s_640_s42", "parts_v8s_640_s42_zoom"]:
    src = os.path.join(OUT, n, "weights", "best.pt")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUT, n + ".pt")); print("복사:", n + ".pt", "→ 드라이브 캡디/runs/")'''))

nb = {"cells": C, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CarDD_04_부품분할.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장:", out, len(C), "셀")
