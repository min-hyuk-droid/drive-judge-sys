# -*- coding: utf-8 -*-
"""C1 — 커리큘럼 러닝 (쉬운 사진 → 어려운 사진).

사진을 '그 사진에서 가장 작은 손상의 면적'으로 나눠, 쉬운 사진부터 단계마다 더해 간다.
라벨은 지우지 않는다 (작은 손상 라벨만 지우면 모델이 그것을 배경으로 배운다).

    단계  새로 더하는 사진                  누적 (train)   에폭
    s1    모든 손상 >= 128²                 1,580장        20
    s2    가장 작은 손상 64²~128²            2,139장        20
    s3    가장 작은 손상 32²~64²             2,584장        20
    s4    가장 작은 손상 < 32² (= 전체)      2,816장        40

R0-a 와 맞춘 것 (R0-a 체크포인트에서 확인한 실제 값)
    optimizer=auto 가 고른 AdamW · momentum 0.9 · warmup_bias_lr 0
    학습률 0.001 → 1e-5 직선 감소 (100 에폭) — 단계마다 이 직선의 해당 구간을 그대로 이어 받는다
    워밍업 3 에폭은 s1 에만, mosaic 끄기는 전체 마지막 10 에폭(s4 끝)에만
    v8s · 640 · batch 13 · seed 42 · 그 밖은 기본값
R0-a 와 다른 것
    단계가 바뀔 때 AdamW 의 내부 상태(모멘트)가 새로 시작한다.
    최종 가중치는 s4 안에서 검증 점수가 가장 좋은 에폭 (R0-a 는 100 에폭 전체에서 고름).

Colab 노트북 셀에 그대로 들어간다 (notebooks/_build/build_nb_train.py).
로컬 시험:  python src/experiments/curriculum.py --smoke
"""
import json, os, shutil

CL_STAGES = [("s1", 128 ** 2, 20), ("s2", 64 ** 2, 20), ("s3", 32 ** 2, 20), ("s4", 0, 40)]
CL_EXPECT = [1580, 2139, 2584, 2816]
BASE_LR, BASE_LRF = 0.001, 0.01

# C2 — 처음부터 전체 사진, 단계마다 어려운 사진만 반복해 비중을 키운다 (2026-10-05)
#   사진 난이도 = 그 사진에서 가장 작은 손상의 면적
#     E  >=128² 1,580장 · M1 64²~128² 559장 · M2 32²~64² 445장 · H <32² 232장
#   단계 (각 20 에폭)   E  M1 M2 H 반복   한 에폭 사진 수
#     s1                1  1  1  1        2,816
#     s2                1  1  1  2        3,048
#     s3                1  1  2  3        3,725
#     s4                1  2  2  3        4,284
#   총 80 에폭 = 사진 노출 277,460회 (R0-a 100 에폭 × 2,816 = 281,600 의 98.5%) → 학습량(업데이트 횟수)을 R0-a 와 맞춤
#   사진별 노출: E 80회 · M1 100회 · M2 120회 · H 180회 (R0-a 는 전부 100회)
#   → 제안된 방식 "작은 물체는 크게, 큰 물체는 작게" 를 학습 노출로 구현. C1 의 결함(어려운 사진 노출 40~80%)을 고침
DIFF_BINS = [("E", 128 ** 2, 1e18), ("M1", 64 ** 2, 128 ** 2), ("M2", 32 ** 2, 64 ** 2), ("H", 0, 32 ** 2)]
CL2_STAGES = [("s1", {"E": 1, "M1": 1, "M2": 1, "H": 1}, 20), ("s2", {"E": 1, "M1": 1, "M2": 1, "H": 2}, 20),
              ("s3", {"E": 1, "M1": 1, "M2": 2, "H": 3}, 20), ("s4", {"E": 1, "M1": 2, "M2": 2, "H": 3}, 20)]
CL2_EXPECT = [2816, 3048, 3725, 4284]


def _difficulty(min_area):
    return next(b for b, lo, hi in DIFF_BINS if lo <= min_area < hi)


def cl_lists(data, ann_json, names, stages=CL_STAGES, expect=CL_EXPECT, sub="curriculum"):
    """단계별 train 사진 목록(txt)과 데이터 설정(yaml)을 만든다.

    단계의 두 번째 값이 숫자면 C1 방식(그 면적 이상인 사진만, 누적),
    dict 면 C2 방식(전체 사진, 난이도별 반복 횟수)."""
    j = json.load(open(ann_json, encoding="utf-8"))
    per = {}
    for a in j["annotations"]:
        per.setdefault(a["image_id"], []).append(a["area"])
    d = os.path.join(data, sub); os.makedirs(d, exist_ok=True)
    ymls = []
    for k, (sn, spec, _) in enumerate(stages):
        if isinstance(spec, dict):
            sel = [im["file_name"] for im in j["images"]
                   for _ in range(spec[_difficulty(min(per.get(im["id"], [1e18])))])]
        else:
            sel = [im["file_name"] for im in j["images"] if min(per.get(im["id"], [1e18])) >= spec]
        txt = os.path.join(d, "%s.txt" % sn)
        open(txt, "w", encoding="utf-8").write(
            "\n".join(os.path.join(data, "images", "train", f).replace("\\", "/") for f in sel) + "\n")
        yml = os.path.join(d, "%s.yaml" % sn)
        with open(yml, "w", encoding="utf-8") as f:
            f.write("path: %s\ntrain: %s\nval: images/val\n\nnames:\n" % (data.replace("\\", "/"), txt.replace("\\", "/")))
            for i, n in enumerate(names): f.write("  %d: %s\n" % (i, n))
        ok = (expect is None) or (len(sel) == expect[k])
        print("%s  사진 %4d장%s" % (sn, len(sel), "" if ok else "  <- 예상 %d장과 다름, 확인 필요" % expect[k]))
        ymls.append(yml)
    return ymls


def _lf(e, total):
    return 1 - (1 - BASE_LRF) * e / total     # R0-a 의 학습률 배율 (직선)


def _epochs_done(run_dir):
    csv = os.path.join(run_dir, "results.csv")
    return max(0, len(open(csv).read().strip().splitlines()) - 1) if os.path.exists(csv) else 0


def curriculum_run(name, data, out, ann_json, names, stages=CL_STAGES, expect=CL_EXPECT,
                   imgsz=640, seed=42, batch=13, model="yolov8s-seg.pt", sub="curriculum", **extra):
    from ultralytics import YOLO
    extra.setdefault("plots", True)
    final = os.path.join(out, "cardd_%s.pt" % name)
    if os.path.exists(final):
        print(name, "— 이미 끝난 실행:", final); return final
    ymls = cl_lists(data, ann_json, names, stages, expect, sub)
    total = sum(ep for _, _, ep in stages)
    start, prev = 0, model
    for (sn, _, ep), yml in zip(stages, ymls):
        end = start + ep
        rn = "%s_%s" % (name, sn)
        run_dir = os.path.join(out, rn)
        last = os.path.join(run_dir, "weights", "last.pt")
        done = os.path.join(out, "cardd_%s_last.pt" % rn)
        lr0, lrf = BASE_LR * _lf(start, total), _lf(end, total) / _lf(start, total)
        if os.path.exists(done):
            print(rn, "— 끝난 단계, 건너뜀")
        elif os.path.exists(last) and 0 < _epochs_done(run_dir) < ep:
            print(rn, "— 저장된 지점에서 이어서 학습"); YOLO(last).train(resume=True)
        elif not (os.path.exists(last) and _epochs_done(run_dir) >= ep):
            print("%s  에폭 %d~%d  학습률 %.6f -> %.6f  사진 목록 %s" % (rn, start, end, lr0, lr0 * lrf, yml))
            YOLO(prev).train(data=yml, imgsz=imgsz, epochs=ep, batch=batch, seed=seed, deterministic=True,
                             optimizer="AdamW", lr0=lr0, lrf=lrf, momentum=0.9, warmup_bias_lr=0.0,
                             warmup_epochs=3.0 if start == 0 else 0.0,
                             close_mosaic=10 if end == total else 0, patience=total,
                             save_period=-1, project=out, name=rn, exist_ok=True, **extra)
        if not os.path.exists(done):
            shutil.copy2(last, done)
        prev, start = done, end
    shutil.copy2(os.path.join(run_dir, "weights", "best.pt"), final)
    print("가중치 저장:", final)
    return final


if __name__ == "__main__":
    import sys, tempfile
    if "--smoke" in sys.argv:          # 로컬 CPU 시험: 단계마다 1 에폭, 사진 일부, 작은 크기
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data = os.path.join(root, "data", "CarDD_yolo")
        ann = os.path.join(root, "data", "annotations", "instances_train2017.json")
        out = tempfile.mkdtemp(prefix="cl_smoke_")
        names = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
        curriculum_run("smoke", data, out, ann, names,
                       stages=[("s1", 128 ** 2, 1), ("s2", 64 ** 2, 1), ("s3", 32 ** 2, 1), ("s4", 0, 2)],
                       imgsz=160, batch=8, device="cpu", workers=0, fraction=0.02, plots=False)
        print("시험 출력:", out)
    if "--smoke2" in sys.argv:         # C2 로컬 시험: 목록은 실제 설정 그대로, 학습은 단계마다 1 에폭
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data = os.path.join(root, "data", "CarDD_yolo")
        ann = os.path.join(root, "data", "annotations", "instances_train2017.json")
        out = tempfile.mkdtemp(prefix="cl2_smoke_")
        names = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
        curriculum_run("smoke2", data, out, ann, names,
                       stages=[(sn, spec, 1) for sn, spec, _ in CL2_STAGES], expect=CL2_EXPECT, sub="curriculum_cl2",
                       imgsz=160, batch=8, device="cpu", workers=0, fraction=0.01, plots=False)
        print("시험 출력:", out)
