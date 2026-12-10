# 두올낫 (Do or Not): 차량 외관 손상 탐지 및 손상 정도 평가 시스템 (drive-judge-sys)

차량 손상 사진 한 장으로 **운행 가능 / 점검 권장 / 수리 필요 / 판정 불가** 중 하나를 고르고, 그 판정의 법령 근거를 함께 보여 주는 웹 시스템이다.
주 이용자는 손상을 보고 운행 여부를 스스로 판단하기 어려운 초보 운전자와 차량에 대해 잘 모르는 운전자로 잡았다.

캡스톤디자인 26-2-P04 · 강상헌, 성민혁 · 2026 가을학기

> 저장소에는 코드와 분석 기록만 올린다. 데이터(CarDD, AI Hub 사진)와 모델 가중치는 올리지 않는다.
> 판정은 외관 사진과 사용자 응답에 기반한 참고 정보이며, 실제 차량의 안전성을 확정하거나 전문 정비사의 점검을 대체하지 않는다.

## 동작 흐름

```
사진 한 장 → 손상 검출 (YOLOv8s-seg 2개 앙상블 + 작은 손상 마스크 보정)
          → 부위 인식 (14개 부위)
          → 확인 질문 (사진으로 알기 어려운 것만)
          → 판정 규칙 (손상 종류 × 부위, 법령 조문 대조)
          → 판정 + 손상별 이유 + 근거 조문 + 다음에 할 일
```

검출이 틀렸을 때 사용자가 고칠 수 있다.

- **잘못 잡은 손상 빼기**: 결과 화면에서 손상을 빼면 그 손상 없이 다시 판정한다. 언제든 되돌릴 수 있다.
- **놓친 손상 추가 (SAM, 강상헌)**: 놓친 손상마다 박스를 그리면 SAM 2.1(tiny)이 마스크를 만든다. 미리보기로 확인하고 확정하면 다시 판정한다. 한 번에 박스 1~8개.

## 구성

| 단계 | 내용 | 파일 |
|---|---|---|
| 손상 검출 | CarDD 2,816장 + AI Hub 실사진 157,547장으로 학습한 YOLOv8s-seg 두 개(시작 가중치와 시드만 다름)의 앙상블. 종류가 같고 박스 IoU 0.55 이상이면 묶고, 신뢰도는 평균 | `src/decision/run_photo.py` |
| 작은 손상 보정 | 마스크 면적 128² 화소 미만인 손상만 잘라 확대해 U-Net 기반 모듈로 마스크를 다시 그림 | `src/refine/mask_refine.py`, `run_photo.refine_small` |
| 부위 인식 | AI Hub 부품 라벨 약 10.9만 장으로 학습한 14개 부위 분할 모델. 손상은 마스크가 가장 많이 겹치는 부위로 정하고, 램프 영역이 10% 넘게 덮으면 램프로 봄 | `run_photo.py` |
| 판정 규칙 (v8) | 손상 종류와 부위 조합마다 근거 조문을 붙인 규칙표. 학습 모델이 아님 | `src/decision/judge.py` |
| 웹 | 사진 올리기, 확인 질문, 판정과 근거, 다음에 할 일, 근처 정비소 링크, 손상 빼기 / 추가 | `web/` |

판정 규칙 기준 문서는 `docs/analysis/판정규칙_정의서_초안.txt`, 조문 원문 대조는 `docs/analysis/법령근거_정리.txt`에 있다.

## 판정 규칙 (v8, 2026-11-27)

| 손상 | 판정 | 근거 |
|---|---|---|
| 램프 손상 | 수리 필요 | 자동차관리법 시행규칙 별표 15 18) 등화장치 |
| 사이드미러 깨짐, 찌그러짐 | 수리 필요 | 자동차규칙 제50조 |
| 타이어 손상, 휠 깨짐, 휠 찌그러짐 | 수리 필요 | 자동차규칙 제12조 2항 |
| 유리 파손 | 수리 필요 | 자동차규칙 제94조 |
| 철판(패널) 찢어짐 | 수리 필요 | 자동차규칙 제19조 |
| 범퍼 등 깨짐 | 점검 권장 (구멍, 찢어짐, 날카로움 답이 '예'면 수리 필요) | 직접 금지 조문 없음 |
| 찌그러짐 | 접힘, 깊은 패임 '예'면 점검 권장 / '아니오'면 운행 가능 / 답 없으면 점검 권장. 두 부위 이상에 걸치면 점검 권장 | 별표 15 12) 가), 금감원 경미손상 기준 |
| 긁힘 | 운행 가능 | 운행 제한 조문 없음 |

- 손상이 여러 개면 가장 심한 판정을 따른다. 확실한 찌그러짐, 긁힘이 3개 이상이고 그중 찌그러짐이 있으면 점검 권장 이상으로 둔다.
- 모델 확신도가 낮은 수리 필요는 점검 권장으로 낮춘다.
- 덜렁거림, 라이트 점등, 날카로운 돌출처럼 사진으로 알기 어려운 것은 확인 질문으로 묻고, '예'면 판정을 올린다.
- 손상을 하나도 못 찾으면 판정 불가로 두고 다시 찍도록 안내한다.

## 결과

평가 데이터는 차량 단위로 학습 데이터와 나누었고, 채택 기준은 결과를 보기 전에 정했다.

| 항목 | 결과 | 기록 |
|---|---|---|
| 검출 (AI Hub 검사 사진 9,935장, 오경보를 기준 모델과 맞춤) | 찌그러짐 사진 찾기 35.5% → 72.0%, 깨짐 33.7% → 80.9% (CarDD만 학습한 기준 모델 → 실사진 추가 학습 단일 모델) | `docs/analysis/AIHub_본학습_사전등록.txt` |
| 검출 AP (AI Hub 검증 6,000장) | 앙상블 찌그러짐 79.3, 깨짐 80.1 (단일 모델 78.1, 78.6). 대신 CPU 검출 시간 0.29초 → 0.58초 | `docs/analysis/S4앙상블_사전등록.txt` |
| 작은 손상 보정 (CarDD 검증) | 마스크 IoU 64² 미만 62.4 → 69.6, 64²~128² 71.5 → 72.7. 찾는 비율은 그대로 | `docs/analysis/M1b_S4_재확인_사전등록.txt` |
| 부위 인식 (검사 3,646장, 손상 10,995개) | 88.3% (합격선 80%). 헤드램프 53.2%, 리어램프 59.2%로 램프가 약함 | `docs/analysis/부위모델_사전등록.txt` |
| 운행 판정 (규칙 수정에 쓰지 않은 평가 사진 100장, 현재 규칙 v8) | 사진만: 수리 필요 35대 중 2대를 운행 가능으로 분류, 3단계 일치 48.5%. 확인 질문에 정답 기준으로 답한 경우: 0/35, 3단계 일치 59.8% | `docs/analysis/판정정답_200장_절차.txt`, `src/analysis/judge_compare_v6_v8.py` |

운행 판정 정답이 있는 공개 데이터가 없어 AI Hub 240장과 CarDD 60장으로 정답 300장을 직접 만들었다. 앞의 200장은 규칙을 고치는 데 썼으므로 결과는 나머지 100장으로만 보고한다.

## 한계

- 판정 정답 300장은 정비 전문가가 아닌 연구자 한 명이 매겼다.
- 외관 사진만 보므로 프레임, 하체, 실내 상태는 알 수 없다.
- 검출기는 이격(틈 벌어짐)을 학습하지 않았다. 300장에서 나온 위험 오류 3건이 모두 이격이었고, 덜렁거림 질문으로 잡혔다.
- 타이어 바람 빠짐은 CarDD에만 라벨이 있어 실사진에서는 잘 잡지 못한다.
- 찌그러짐은 크기 기준을 뺐기 때문에, 넓고 얕은 찌그러짐도 접힘, 패임 답이 '아니오'면 운행 가능으로 나올 수 있다.
- 틀린 판정은 대부분 운행 가능인 차를 점검 권장으로 낸 쪽(안전 쪽)이다.

## 웹 실행

```
pip install -r requirements.txt   # 처음 한 번 (Python 3.13, CPU에서 확인한 버전)
python -I web/server.py           # "준비 완료"가 뜨면 크롬에서 http://localhost:8000
```

가중치 5개를 `models/`에 넣어야 한다 (가중치는 공개하지 않음): `cardd_s4_last.pt`, `cardd_s4b_last.pt` (손상 검출), `refine_m1b.pt` (작은 손상 보정), `aihubpart_v8s_640_last.pt` (부위 인식), `sam2.1_t.pt` (놓친 손상 추가).
예시 사진을 쓰려면 `data/judge_gt2/images/`도 드라이브에서 받아 둔다. 올린 사진은 디스크에 저장하지 않고, 서버를 끄면 분석 결과도 사라진다.

| API | 하는 일 |
|---|---|
| `POST /api/analyze` | 검출 + 부위 인식 + 질문 없는 판정 |
| `POST /api/judge` | 같은 사진을 운전자 답으로 다시 판정 (모델 다시 안 돌림) |
| `POST /api/exclude` | 잘못 잡은 손상 빼기 / 되돌리기 후 다시 판정 |
| `POST /api/sam/preview`, `/api/sam/commit` | 놓친 손상 마스크 미리보기, 추가 후 다시 판정 |
| `GET /api/samples` | 시연용 예시 사진 목록 |

## 폴더 구조

```
src/
  decision/      검출 실행(run_photo.py), 판정 규칙(judge.py), 문턱값(decide.py)
  refine/        작은 손상 마스크 보정 모듈
  analysis/      평가 · 비교 스크립트
  experiments/   개선 실험 (검증셋에서 고르고 테스트셋은 한 번만)
  data/ label/ scale/   데이터 준비, 라벨 도구, 길이 측정 실험
web/             서버(server.py), SAM 수동 추가(sam_manual.py), 화면(static/)
notebooks/       Colab 학습 노트북
docs/analysis/   실험마다 학습 전에 적은 사전등록과 결과 기록
results/         분석 결과 (json, txt)

저장소에 올리지 않는 것 (.gitignore): data/, models/, 논문
```

## 실행 방법

1. 저장소 받기 (처음 한 번)
   ```
   git clone https://github.com/min-hyuk-droid/drive-judge-sys.git
   ```
3. 작업할 때마다 **main에 바로 올리지 않는다**
   ```
   git checkout main && git pull                 # 최신본 받기
   git checkout -b 내이름/할일                     # 예: sangheon/question-text
   (수정)
   git add 고친파일 && git commit -m "무엇을 왜 고쳤는지"
   git push -u origin 내이름/할일
   ```
4. GitHub에서 **Pull Request**를 만들면 확인 후 main에 합친다.
5. 사진, 가중치는 커밋하지 않는다 (`.gitignore`가 막지만, `git add -A` 대신 고친 파일만 add 할 것).


---

<details>
<summary>9월 초기 기록 (CarDD 검출 분석 단계, 지금 시스템과 다름)</summary>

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

</details>
