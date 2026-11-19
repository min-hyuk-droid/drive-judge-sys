# -*- coding: utf-8 -*-
"""예측 마스크 넓이 계산.

Ultralytics 의 r.masks.data 는 여백(letterbox)이 붙은 추론 해상도(예: 1024×1024)라서
'화소 수 × 원본넓이/추론넓이' 로 환산하면 여백만큼(3:2 사진이면 약 0.67배) 작게 나온다.
원본 좌표로 주어지는 다각형 r.masks.xy 를 원본 크기로 채워 세야 정확하다.
검증: src/analysis/verify_area.py · 경위: docs/정정사항.md 1절
"""
import numpy as np
import cv2


def poly_areas(r, W, H):
    """결과 r 의 예측 마스크마다 원본 해상도 기준 넓이(화소 수)를 돌려준다."""
    out = []
    for pg in r.masks.xy:
        mk = np.zeros((H, W), np.uint8)
        if len(pg) >= 3:
            cv2.fillPoly(mk, [np.asarray(pg).round().astype(np.int32)], 1)
        out.append(float(mk.sum()))
    return out
