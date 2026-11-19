# -*- coding: utf-8 -*-
"""저장소 기준 경로 모음. 모든 스크립트가 여기서 경로를 가져온다.

    캡디/
      data/annotations/   instances_{train,val,test}2017.json · image_info.xlsx
      data/{train,val,test}2017/   CarDD 이미지
      data/CarDD_yolo/    YOLO 형식 (images/ · labels/ · dataset.yaml)
      data/cache/         예측 저장본 (cache_<split>_<imgsz>.json)
      data/external/      외부 조사 자료
      models/             가중치 (.pt)
      paper/              논문 PDF · 추출 그림
      results/            분석 결과 (json)
      docs/analysis/      분석 보고서 (txt)
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA = os.path.join(ROOT, "data")
ANN = os.path.join(DATA, "annotations")
IMAGES = {s: os.path.join(DATA, "%s2017" % s) for s in ("train", "val", "test")}
YOLO_ROOT = os.path.join(DATA, "CarDD_yolo")
YOLO_LABELS = os.path.join(YOLO_ROOT, "labels")
CACHE = os.path.join(DATA, "cache")
EXTERNAL = os.path.join(DATA, "external")

MODELS = os.path.join(ROOT, "models")
PAPER = os.path.join(ROOT, "paper")

RESULTS = os.path.join(ROOT, "results")
RESULTS_SAMPLE = os.path.join(RESULTS, "sample28")
RESULTS_EXP = os.path.join(RESULTS, "experiments")
FIGURES = os.path.join(RESULTS, "figures")
REPORTS = os.path.join(ROOT, "docs", "analysis")

WEIGHTS = {
    "yolov8s": os.path.join(MODELS, "yolov8s_cardd.pt"),
    "yolo11x": os.path.join(MODELS, "yolo11x_cardd.pt"),
}


def sample28():
    """앞선 28장 표본 분석에 쓴 파일 목록 (results/sample28/pick_list.txt)."""
    p = os.path.join(RESULTS_SAMPLE, "pick_list.txt")
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


for _d in (CACHE, EXTERNAL, RESULTS, RESULTS_SAMPLE, RESULTS_EXP, FIGURES, REPORTS):
    os.makedirs(_d, exist_ok=True)
