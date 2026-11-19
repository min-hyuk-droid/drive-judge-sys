# -*- coding: utf-8 -*-
"""P2 — YOLOv8s-seg 에 stride 4 검출층(P2)을 더한 모델.

왜 (R0-a, val 진단 · 2026-10-05)
    64² 미만 손상은 박스로는 찾는데(AP50 박스 34.5 / 마스크 35.2) 엄격한 기준에서 마스크가 무너진다
    (32²~64² 박스 AP 20.9 / 마스크 AP 12.4). 640 입력의 마스크 프로토타입이 160×160 이라
    32² 미만 손상(640 에서 짧은 변 약 17px)은 마스크에서 4px 남짓이다.
    YOLOv8-seg 는 프로토타입을 가장 촘촘한 층에서 만들기 때문에 P2 를 붙이면
    검출층이 stride 8 → 4 로 촘촘해지고 프로토타입도 160 → 320 으로 두 배가 된다 (로컬에서 확인).

설정
    Ultralytics 에는 세그멘테이션용 P2 설정이 없어서 검출용 yolov8-p2.yaml 의 Detect 를 Segment 로 바꿔 만든다.
    COCO 사전학습 yolov8s-seg.pt 에서 이름·모양이 같은 층만 가져온다 (새 P2 부분은 처음부터 학습).
    정답 마스크 해상도를 프로토타입에 맞춰 mask_ratio 2 로 둔다 (구조상 필요).
    나머지는 R0-a 와 같다. optimizer 는 R0-a 에서 auto 가 실제로 고른 값(AdamW, lr 0.001, momentum 0.9,
    warmup_bias_lr 0)을 직접 적어 Ultralytics 버전이 바뀌어도 같게 한다.

Colab 노트북 셀에 그대로 들어간다 (notebooks/_build/build_nb_train.py).
로컬 시험:  python src/experiments/p2_seg.py --smoke
"""
import os, re

# mask_ratio 2: 정답 마스크도 프로토타입과 같은 320 (640/2) 으로 만든다. 기본값 4 로 두면 정답이 160 으로 만들어져
#   학습 때 320 으로 늘려 쓰고(새 정보 없음) 검증 때는 모양이 안 맞아 멈춘다 (로컬 시험에서 확인). 구조상 필요한 값.
P2_ARGS = dict(optimizer="AdamW", lr0=0.001, momentum=0.9, warmup_bias_lr=0.0, pretrained="yolov8s-seg.pt", mask_ratio=2)


def patch_validator(proto_stride=2):
    """학습 중 검증기가 '마스크 = 입력/4' 로 고정 가정하는 두 곳만 고친다 (P2 는 입력/2).

    1. 마스크를 박스 모양으로 자를 때 쓰는 입력 크기: 4×프로토타입 → 2×프로토타입
    2. 검증용 정답 마스크는 입력/4 로 만들어지므로, 비교 직전에 예측 마스크를 정답 크기로 줄인다
       (학습 중 best.pt 고르기와 기록에만 쓰임. 최종 판정은 원본 해상도로 따로 잰다)
    학습 손실과 추론(predict)은 실제 텐서 크기를 쓰므로 고칠 필요 없음.
    """
    import torch.nn.functional as F
    from ultralytics.models.yolo.segment import val as SV
    V = SV.SegmentationValidator
    if not hasattr(V, "_orig_postprocess"):
        V._orig_postprocess, V._orig_process_batch = V.postprocess, V._process_batch

    def postprocess(self, preds):
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        out = super(V, self).postprocess(preds[0])
        imgsz = [proto_stride * x for x in proto.shape[2:]]
        for i, pred in enumerate(out):
            coefficient = pred.pop("extra")
            pred["masks"] = self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
        return out

    def process_batch(self, preds, batch):
        gm, pm = batch["masks"], preds["masks"]
        if pm.numel() and gm.numel() and tuple(pm.shape[-2:]) != tuple(gm.shape[-2:]):
            preds = dict(preds)
            preds["masks"] = F.interpolate(pm[None].float(), tuple(gm.shape[-2:]), mode="bilinear",
                                           align_corners=False)[0].gt_(0.5)
        return V._orig_process_batch(self, preds, batch)

    V.postprocess, V._process_batch = postprocess, process_batch


def unpatch_validator():
    from ultralytics.models.yolo.segment import val as SV
    V = SV.SegmentationValidator
    if hasattr(V, "_orig_postprocess"):
        V.postprocess, V._process_batch = V._orig_postprocess, V._orig_process_batch


def make_p2_yaml(dst_dir, nc=6):
    """yolov8s-seg-p2.yaml 을 만든다. 파일 이름의 's' 로 모델 크기가 정해진다."""
    import ultralytics
    src = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "models", "v8", "yolov8-p2.yaml")
    s = open(src, encoding="utf-8").read().replace("nc: 80", "nc: %d" % nc)
    s, n = re.subn(r"- \[\[(.*?)\], 1, Detect, \[nc\]\]", r"- [[\1], 1, Segment, [nc, 32, 256]]", s)
    assert n == 1, "yolov8-p2.yaml 의 Detect 줄을 찾지 못함 (Ultralytics 버전 확인)"
    dst = os.path.join(dst_dir, "yolov8s-seg-p2.yaml")
    open(dst, "w", encoding="utf-8").write(s)
    return dst


if __name__ == "__main__":
    import sys, tempfile
    if "--smoke" in sys.argv:          # 로컬 CPU 시험: 1 에폭, 사진 일부, 작은 크기
        from ultralytics import YOLO
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        out = tempfile.mkdtemp(prefix="p2_smoke_")
        y = make_p2_yaml(out)
        patch_validator()
        try:
            YOLO(y).train(data=os.path.join(root, "data", "CarDD_yolo", "dataset.yaml"), imgsz=160, epochs=2, batch=8,
                          seed=42, deterministic=True, device="cpu", workers=0, fraction=0.03, plots=False,
                          project=out, name="smoke", exist_ok=True, **P2_ARGS)
        finally:
            unpatch_validator()
        # 추론 경로 확인: 원본 크기 마스크가 나오는지
        r = YOLO(os.path.join(out, "smoke", "weights", "last.pt")).predict(
            os.path.join(root, "data", "CarDD_yolo", "images", "val", "000004.jpg"), imgsz=160, conf=0.001,
            device="cpu", verbose=False)[0]
        print("추론 마스크:", None if r.masks is None else tuple(r.masks.data.shape), "원본:", r.orig_shape)
        print("시험 출력:", out)
