#!/usr/bin/env bash
# R3 (640 · multi_scale 0.5) 평가 전 과정. 가중치 models/cardd_v8s_640_s42_ms05.pt 가 생기면 시작.
# 판정 규칙은 docs/다음작업.md '앙상블' 절과 ensemble.py 머리말 (결과 보기 전 고정, 2026-09-29).
set -e
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
W=cardd_v8s_640_s42_ms05
until [ -f "models/$W.pt" ]; do sleep 30; done
sleep 20   # 복사 중일 수 있어 잠시 대기
python -c "import torch;a=torch.load('models/$W.pt',map_location='cpu',weights_only=False)['train_args'];print('R3 설정',{k:a.get(k) for k in ['imgsz','batch','seed','multi_scale','epochs']})"

for sp in val test; do python src/experiments/cache_preds.py $sp 640 --weights $W | tail -1; done
python src/analysis/hard3_failure.py val cache_val_640_$W | tail -1

A=cache_val_640_cardd_v8s_640_s42; B=cache_val_640_cardd_v8s_640_s7; R1=cache_val_1024_cardd_v8s_1024_s42; R3=cache_val_640_$W
echo; echo "######## 1. R3 단독 vs R0-a (val)"
(cd src/experiments && python judge_train.py val $A $B $R3 | sed -n '3,12p' && python compare_caches.py val $A $R3 | sed -n '3,12p')

python src/experiments/ensemble.py val E4 $A $B $R1 $R3
python src/experiments/ensemble.py val E5 $A $R1 $R3
for e in E4 E5; do python src/analysis/hard3_failure.py val cache_val_ens_$e | tail -1; done
for e in E4 E5; do
  echo; echo "######## 2. $e vs E2 (val, 노이즈 = R0-a vs R0-b)"
  (cd src/experiments && python judge_train.py val cache_val_ens_E2 $B cache_val_ens_$e $A | sed -n '3,12p' && python compare_caches.py val cache_val_ens_E2 cache_val_ens_$e | sed -n '3,12p')
done
echo; echo "######## 끝 — 채택 판정 후 test 는 채택된 것만 1회 (자동으로 돌리지 않음)"
