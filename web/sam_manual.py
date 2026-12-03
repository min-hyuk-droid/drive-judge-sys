# -*- coding: utf-8 -*-
"""두올낫: 사용자 Box / Point 프롬프트로 SAM 2.1 Tiny 마스크 생성.

손상 클래스는 SAM이 추정하지 않는다. 사람이 지정한 클래스와 추론 마스크를
web/server.py에서 검토·확정한 다음 기존 judge.py에 입력한다.
기존 YOLO 모델 가중치 및 판정 규칙을 변경하지 않는다.
"""
import os
import cv2
import numpy as np

from paths import MODELS

UNKNOWN_PART_CODE = "unknown"  # 부위를 알 수 없으면 추정하지 않는다.
SAM_WEIGHTS = os.environ.get("SAM_WEIGHTS") or os.path.join(MODELS, "sam2.1_t.pt")
_model = None


class SamNotReady(RuntimeError):
    """SAM 가중치/설치가 아직 준비되지 않음."""


def load_sam():
    global _model
    if _model is not None:
        return _model
    if not os.path.isfile(SAM_WEIGHTS):
        raise SamNotReady(
            "직접 손상 추가에 필요한 모델 파일이 없어요. models/sam2.1_t.pt 를 넣거나 SAM_WEIGHTS 환경변수를 지정해 주세요."
        )
    try:
        from ultralytics import SAM
    except ImportError as exc:
        raise SamNotReady("직접 손상 추가를 쓰려면 ultralytics 패키지가 필요해요.") from exc
    _model = SAM(SAM_WEIGHTS)
    return _model


def validate_prompts(raw, width, height, allowed_classes, allowed_parts=None):
    """클라이언트 프롬프트를 서버 이미지 좌표계에 맞춰 검증한다."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= 8:
        raise ValueError("손상 Box는 한 번에 1~8개까지 지정할 수 있어요.")
    normalized = []
    for number, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Box {number}: 형식이 올바르지 않아요.")
        cls = item.get("cls")
        if not isinstance(cls, str) or cls not in allowed_classes:
            raise ValueError(f"Box {number}: 손상 종류를 선택해 주세요.")
        bbox = item.get("box")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Box {number}: 사각형 좌표가 잘못됐어요.")
        try:
            vals = [float(v) for v in bbox]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Box {number}: 사각형 좌표가 숫자가 아니에요.") from exc
        if not all(np.isfinite(v) for v in vals):
            raise ValueError(f"Box {number}: 유효하지 않은 좌표예요.")
        x1, y1, x2, y2 = vals
        if not (0 <= x1 < x2 < width and 0 <= y1 < y2 < height):
            raise ValueError(f"Box {number}: 사진 안쪽으로 사각형을 지정해 주세요.")
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            raise ValueError(f"Box {number}: 사각형이 너무 작아요.")
        points = item.get("points", [])
        labels = item.get("labels", [])
        if not isinstance(points, list) or not isinstance(labels, list) or len(points) != len(labels) or len(points) > 40:
            raise ValueError(f"Box {number}: 점은 최대 40개까지 지정할 수 있어요.")
        clean_pts = []
        for p in points:
            if not isinstance(p, list) or len(p) != 2:
                raise ValueError(f"Box {number}: 점 좌표 형식이 잘못됐어요.")
            try:
                xx, yy = float(p[0]), float(p[1])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Box {number}: 점 좌표가 숫자가 아니에요.") from exc
            if not (np.isfinite(xx) and np.isfinite(yy) and 0 <= xx < width and 0 <= yy < height):
                raise ValueError(f"Box {number}: 점을 사진 안쪽에 찍어 주세요.")
            clean_pts.append([round(xx), round(yy)])
        if any(type(v) is not int or v not in (0, 1) for v in labels):
            raise ValueError(f"Box {number}: Positive(1)/Negative(0) 점만 지원해요.")
        if clean_pts and 1 not in labels:
            raise ValueError(f"Box {number}: Point를 쓴다면 Positive 점을 하나 이상 찍어 주세요.")
        # SAM 손상은 차량 부위를 직접 선택. 모를 때만 명시적 '잘 모르겠음' 허용.
        part_override = item.get("part_override")
        if (not isinstance(part_override, str) or
                allowed_parts is None or part_override not in allowed_parts):
            raise ValueError(f"Box {number}: 차량 부위를 직접 선택해 주세요.")
        normalized.append({"cls": cls, "box": [round(v) for v in vals],
                           "points": clean_pts, "labels": labels,
                           "part_override": part_override})
    return normalized


def predict_masks(img, prompts):
    """각 Box를 개별 SAM 프롬프트로 실행해 HxW uint8 마스크 목록을 반환."""
    model = load_sam()
    height, width = img.shape[:2]
    masks = []
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    for item in prompts:
        kwargs = {"bboxes": [item["box"]], "device": device, "verbose": False}
        # Ultralytics SAM: Box 1개와 점 여러 개를 같은 그룹으로 전달하려면
        # points=[[(x,y), ...]], labels=[[1,0,...]] 구조가 필요함.
        if item["points"]:
            kwargs["points"] = [item["points"]]
            kwargs["labels"] = [item["labels"]]
        r = model.predict(img, **kwargs)[0]
        if r.masks is None or r.masks.data.numel() == 0:
            raise ValueError("일부 Box에서 영역을 찾지 못했어요. Box·Point를 조정해 주세요.")
        m = r.masks.data[0].cpu().numpy()
        if m.shape != (height, width):
            m = cv2.resize(m.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
        mk = (m > 0.5).astype(np.uint8)
        # 모델 마스크가 예상 밖으로 퍼져도 사용자 지정 Box 밖은 최종 대상에서 제외.
        x1, y1, x2, y2 = item["box"]
        outside = np.zeros_like(mk)
        outside[y1:y2 + 1, x1:x2 + 1] = 1
        mk *= outside
        if int(mk.sum()) < 8:
            raise ValueError("찾은 영역이 너무 작아요. Box 또는 포함 점(+) 위치를 바꿔 주세요.")
        masks.append(mk)
    return masks
