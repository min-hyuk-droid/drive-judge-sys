# 두올낫 (Do or Not) — 차량 외관 손상 탐지 및 손상 정도 평가 시스템 (drive-judge-sys)

차량 손상 사진 한 장으로 **운행 가능 / 점검 권장 / 수리 필요**를 판정하는 시스템.
손상 탐지(검출기) → 부위 인식(부위 모델) → 손상 정도 평가(자동차관리법 시행규칙 별표15 기반 규칙 + 크기 + 운전자 질문) 순서로 동작한다.

캡스톤디자인 26-2-P04 · 강상헌, 성민혁 · 2026 가을학기 (진행 중)

> 비공개 저장소. 코드만 올린다. 데이터(CarDD · AI Hub 사진), 모델 가중치, 논문는 올리지 않고 따로 보관한다.

## 지금 상태 (2026-11-20)

| 구성 | 파일 | 결과 |
|---|---|---|
| 손상 탐지 | 검출기 2개 앙상블 (YOLOv8s-seg) + 작은 손상 보정 (`src/decision/run_photo.py`) | CarDD mask AP 55.3 |
| 부위 인식 | `models/aihubpart_v8s_640_last.pt` (YOLOv8s-seg) | 손상→부위 88.3% · 묶음 90.5% (`docs/analysis/부위모델_사전등록.txt`) |
| 손상 정도 평가 | `src/decision/judge.py` (v4, 법령 대조 규칙 — 학습 모델 아님) | 새 100장 기준 위험 오류(수리 필요→운행 가능) 사진만 2/35 · 질문 답 반영 0/35, 사진만 위험 오류는 모두 이격 (`docs/analysis/판정정답_200장_절차.txt` 10절) |
| 웹 | `web/` | 사진 1장 → 확인 질문 → 판정 · 법적 근거 · 다음에 할 일 · 정비소 지도 · 분석 자세히(판정 과정 · 적용 기준) (`web/README.txt`) |


## 웹 실행

```
pip install -r requirements.txt   # 처음 한 번 (Python 3.13 · CPU 에서 확인한 버전)
python -I web/server.py           # "준비 완료" 가 뜨면 크롬에서 http://localhost:8000
```

가중치 4개를 `models/` 에 넣어야 한다 (가중치는 공개하지 않음): `cardd_s4_last.pt` · `cardd_s4b_last.pt` · `refine_m1b.pt` · `aihubpart_v8s_640_last.pt`.
예시 사진을 쓰려면 `data/judge_gt2/images/` 도 드라이브에서 받아 둔다.

## 실행 방법

1. 저장소 받기 (처음 한 번)
   ```
   git clone https://github.com/min-hyuk-droid/drive-judge-sys.git
   ```
3. 작업할 때마다 — **main 에 바로 올리지 않는다**
   ```
   git checkout main && git pull                 # 최신본 받기
   git checkout -b 내이름/할일                     # 예: sangheon/question-text
   (수정)
   git add 고친파일 && git commit -m "무엇을 왜 고쳤는지"
   git push -u origin 내이름/할일
   ```
4. GitHub 에서 **Pull Request** 를 만들면 확인 후 main 에 합친다. 할 일은 Issues 에 적고 나눠 맡는다.
5. 사진 · 가중치 는 커밋하지 않는다 (`.gitignore` 가 막지만, `git add -A` 대신 고친 파일만 add 할 것).

---

이 아래는 9월 초기 기록 (CarDD 검출 분석 단계)

# 차량 손상 검출 기반 수리·교체 판정 시스템 (초기)

사고 차량 사진에서 손상 부위와 종류를 찾고, 그 결과로 손상 정도와 수리·교체 여부를 판정하는 시스템.
CarDD 공개 데이터셋을 사용한다.

## 프로젝트가 보려는 것

논문과 기존 연구는 검출 모델의 성능 지표(Mask AP)까지 측정한다.
이 프로젝트는 그 다음 단계를 본다 — 검출 결과로 실제 판정(손상 항목 수, 등급, 수리 방식)을 내리면 얼마나 틀리는가,
그리고 그 한계를 알고도 쓸 수 있으려면 시스템을 어떻게 만들어야 하는가.

## 폴더 구조

```
src/
  data/          데이터 수급·검증·변환
  analysis/      Baseline 분석, 판정 단계 측정, 실패 원인 분석
  experiments/   개선 실험 (검증셋에서 설정 선택 → 테스트셋 1회 평가)
notebooks/       Colab 노트북 (환경 구축 · 추론 분석 · 파인튜닝)
docs/
  analysis/      분석 보고서 (txt)
  정정사항.md     이전 결과의 오류와 정정 내용
results/         분석 결과 (json)

아래는 저장소에 올리지 않는다 (.gitignore)
data/            CarDD 이미지·어노테이션·YOLO 라벨
models/          모델 가중치
paper/           논문 PDF, 추출 그림, 저자 설정 파일
```

## 데이터

- 출처: CarDD 공식 배포본 `CarDD_release.zip` (https://cardd-ustc.github.io)
- 분할: 학습 2,816 · 검증 810 · 평가 374장, 인스턴스 8,740개, 손상 6종
- `src/data/fetch_*.py` 는 공식 zip 의 중앙 디렉터리를 읽어 필요한 폴더만 HTTP 범위 요청으로 받고,
  zip 에 기록된 체크섬과 대조해 검증한다 (전체 5.6GB 를 받지 않음).
- 라이선스: 비상업적 연구·교육 목적으로만 사용 가능하며 이미지 저작권은 원저작자에게 있다.
  **데이터와 데이터 이미지가 들어간 그림는 공개 저장소에 올리지 않는다.**

## 모델

학습된 DCN+ 가중치는 공개되어 있지 않다 (공식 zip 16,026개 · GitHub 1,851개 파일 전수 확인).
Baseline 에는 제3자가 CarDD 로 학습해 공개한 가중치를 사용했다.

| 파일 | 출처 | 비고 |
|---|---|---|
| `yolov8s_cardd.pt` | huggingface.co/abdullahg7/cardd-yolov8s (v2.0) | 50 epoch · 1024px |
| `yolo11x_cardd.pt` | huggingface.co/harpreetsahota/car-dd-segmentation-yolov11 | 300 epoch · 1280px |

학습 분할이 공식 분할과 같은지 확인되지 않아, 정식 수치는 공식 분할로 직접 파인튜닝한 뒤 낼 예정이다
(`notebooks/CarDD_03_파인튜닝.ipynb`).

## 지금까지의 결과 (공식 평가셋 374장)

이전 면적·등급 수치에는 계산 오류가 있었고 아래는 다시 잰 값이다. 자세한 내용은 `docs/정정사항.md`.

| 항목 | 값 |
|---|---|
| Baseline (YOLOv8s, 640px) | Precision 77.7% · Recall 68.5% · Mask AP 55.9 (Ultralytics 평가기) |
| 오류 네 갈래 (1024px) | 정탐 534 · 오분류 21 · 미탐 230 · 오탐 362 |
| 미탐 원인 | 작은 손상 미탐률 45.8% · 얇고 긴 손상 45.6% (전체 29.3%) |
| 오탐 원인 | 중복 검출 142 · 경계 어긋남 91 · 완전 오검출 76 |
| 손상 항목 수 불일치 | 48.7% · 총계 785 → 917 (YOLOv8s) / 740 (YOLO11x) |
| 수리·교체 판정 일치 | 84.5% (YOLOv8s) / 87.2% (YOLO11x) |
| 예측 면적 ÷ 정답 면적 | 1.03 (거의 정확) |
| 손상 등급 불일치 | 24.9% (640px) · 21.5% (1024px) |

### 개선 실험 (학습 없는 후처리 · 테스트셋 1회 평가)

검증셋 810장에서 설정을 고르고 테스트셋 374장으로 한 번 평가했다. `docs/analysis/개선실험_결과.txt`

| | Baseline | 최종 (1024px + 같은 유형 병합) |
|---|---|---|
| 중복 검출 / 장 | 0.33 | **0.09** (유의) |
| 오탐 / 장 | 0.82 | **0.61** (유의) |
| 손상 등급 불일치 | 24.9% | **18.5%** (유의) |
| 미탐률 · mAP | 29.6% · 50.9 | 32.0% · 50.1 (노이즈 범위) |

해상도만 1024 로 올리면 작은 손상 미탐률이 50.4% → 45.0% 로 줄었지만, 병합을 더하면 그 이득이 사라졌다.
병합은 서로 다른 부품에 걸친 같은 유형 손상까지 합치기 때문이다.

논문 기술과 배포 데이터가 다른 곳 3건 — 손상 심각도 컬럼 없음, 인스턴스 9,000+ → 8,740, dent 소형 비율 35%+ → 27.7%.

## 실행

모든 경로는 `src/paths.py` 한 곳에서 정한다. 저장소 최상위 폴더에서 실행한다.

```
pip install ultralytics pycocotools opencv-python pandas openpyxl
```

**1. 데이터 준비** — 어노테이션(`data/annotations/`)은 공식 배포본에서 받아 둔다.

```
python src/data/fetch_split.py all      # 이미지 train 2,816 · val 810 · test 374 (체크섬 검증, 이어받기 가능)
python src/data/verify_zip.py           # 로컬 data/ 전체를 공식 zip 과 CRC32 전수 대조
python src/data/convert.py              # COCO → YOLO 라벨 (data/CarDD_yolo/labels/)
python src/data/build_dataset.py        # 이미지 배치 + dataset.yaml
```

**2. 가중치** — `models/` 에 넣는다 (위 모델 표 참고).

**3. 분석**

```
python src/analysis/analyze374.py yolov8s       # 테스트셋 판정 단계 측정 → results/
python src/analysis/report374.py yolov8s        # → docs/analysis/
python src/analysis/failure_analysis.py yolov8s # 실패 원인 → results/
python src/analysis/failure_report.py yolov8s   # → docs/analysis/

# dent·scratch·crack 실패 유형 7분류 (저장된 예측 사용, 검증셋으로 문제 선정)
python src/analysis/hard3_failure.py val cache_val_640   # → results/hard3_cache_val_640.json
python src/analysis/hard3_gallery.py val cache_val_640   # 유형별 사례 그림 → results/figures/
```

**4. 개선 실험** — 설정은 검증셋에서 고르고 테스트셋은 마지막에 한 번만 평가한다.

```
python src/experiments/cache_preds.py val 640 1024 1280    # 예측 저장 → data/cache/
python src/experiments/cache_preds.py test 640 1024 1280
python src/experiments/exp_val.py                           # 검증셋 실험·설정 선택 → results/experiments/
python src/experiments/exp_test.py                          # 테스트셋 1회 평가
```

**5. 학습** — GPU 가 필요하다. `notebooks/CarDD_03_파인튜닝.ipynb` 를 Colab 에서 실행한다.

공식 zip 은 받는 사람이 몰리면 Google Drive 할당량 초과(Quota exceeded)로 막힌다.
그때는 검증을 마친 로컬 데이터를 묶어 본인 드라이브 `캡디/` 에 올리면 노트북이 그걸 쓴다.

```
python src/data/pack_for_colab.py    # → data/drive_upload/CarDD_data.zip (3.1GB, 파일별 CRC32 목록 포함)
```
