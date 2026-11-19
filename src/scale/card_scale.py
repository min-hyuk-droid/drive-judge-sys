# -*- coding: utf-8 -*-
"""카드 → 축척 (웹 · 평가 공용)

card_corners(model, img)  카드 분할 → 윤곽에서 네 변을 직선으로 맞춰 교점 = 모서리 (둥근 모서리 보정)
card_homography(corners)  카드 평면 mm → 화소 호모그래피 (사진 속 긴 변 = 카드 긴 변 85.60mm)
length_mm(mask, Hpx2mm)   손상 마스크의 최대 길이를 카드 평면 mm 로
"""
import numpy as np, cv2

CW, CH = 85.60, 53.98


def _line(pts):
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([vx, vy]), np.array([x0, y0])


def _intersect(l1, l2):
    (d1, p1), (d2, p2) = l1, l2
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def quad_from_mask(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 200:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    q = None
    for e in np.linspace(0.01, 0.1, 19):
        a = cv2.approxPolyDP(hull, e * peri, True)
        if len(a) == 4:
            q = a.reshape(4, 2).astype(np.float64); break
    if q is None:
        r = cv2.minAreaRect(c); q = cv2.boxPoints(r).astype(np.float64)
    # 변마다 윤곽 점을 모아 직선 맞춤 (모서리 근처 15% 는 둥근 부분이라 뺌)
    P = c.reshape(-1, 2).astype(np.float64); lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]; d = b - a; L = np.linalg.norm(d) + 1e-9; u = d / L
        rel = P - a; t = rel @ u; dist = np.abs(rel @ np.array([-u[1], u[0]]))
        sel = P[(t > 0.15 * L) & (t < 0.85 * L) & (dist < max(3.0, 0.04 * L))]
        lines.append(_line(sel) if len(sel) >= 5 else (u, a))
    out = []
    for i in range(4):
        p = _intersect(lines[i - 1], lines[i])
        out.append(p if p is not None else q[i])
    return np.array(out)


def card_homography(corners):
    """사진 속 모서리 4개 → (mm→화소 H, 화소→mm H). 사진에서 더 긴 변 쌍을 카드 긴 변으로."""
    c = np.asarray(corners, np.float64)
    ctr = c.mean(0); c = c[np.argsort(np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0]))]   # 시계 방향 정렬
    l01 = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[3] - c[2])
    l12 = np.linalg.norm(c[2] - c[1]) + np.linalg.norm(c[0] - c[3])
    if l12 > l01:
        c = np.roll(c, -1, 0)
    dst = np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]])
    Hm = cv2.getPerspectiveTransform(dst, np.float32(c))
    return Hm, np.linalg.inv(Hm)


def card_corners(model, img, conf=0.25):
    H, W = img.shape[:2]
    r = model.predict(img, imgsz=640, conf=conf, verbose=False, device="cpu", retina_masks=True)[0]
    if r.masks is None or len(r.masks) == 0:
        return None
    k = int(r.boxes.conf.argmax())
    m = cv2.resize(r.masks.data[k].cpu().numpy().astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    return quad_from_mask(m)


def length_mm(mask, Hpx2mm):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0.0
    p = cv2.perspectiveTransform(np.vstack(cs).reshape(-1, 1, 2).astype(np.float64), Hpx2mm).reshape(-1, 2)
    h = cv2.convexHull(p.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    return float(np.sqrt(((h[:, None] - h[None]) ** 2).sum(-1)).max())


def card_width_frac(corners, img_w):
    """카드 긴 변(사진 속 두 긴 변의 평균) / 사진 폭. 합성 시험의 '카드 폭' 과 같은 뜻 → decide() 에 넘김."""
    c = np.asarray(corners, np.float64)
    ctr = c.mean(0); c = c[np.argsort(np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0]))]
    e = [np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]
    return float(max(e[0] + e[2], e[1] + e[3]) / 2 / img_w)


def mm_per_px_at(Hpx2mm, xy):
    """한 점에서 화소 1개가 몇 mm 인가 (가로 · 세로 평균)."""
    x, y = xy
    p = cv2.perspectiveTransform(np.float64([[[x, y]], [[x + 1, y]], [[x, y + 1]]]), Hpx2mm).reshape(-1, 2)
    return float((np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[0])) / 2)
