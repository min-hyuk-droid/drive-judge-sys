
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ORDER = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
INPUT_SIZE = 256
MIN_AREA = 128 ** 2
CTX_IN = 2.0

def cbr(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )

class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.c = nn.Sequential(cbr(i + skip, o), cbr(o, o))

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.c(torch.cat([x, s], 1))

class RefineNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.conv1, self.bn1, self.relu, self.pool = r.conv1, r.bn1, r.relu, r.maxpool
        self.extra = nn.Conv2d(7, 64, 7, 2, 3, bias=False)
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.stem = nn.Sequential(cbr(10, 32), cbr(32, 32))
        self.u4 = Up(512, 256, 256)
        self.u3 = Up(256, 128, 128)
        self.u2 = Up(128, 64, 64)
        self.u1 = Up(64, 64, 64)
        self.u0 = Up(64, 32, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb, prior, onehot):
        x = (rgb - self.mean) / self.std
        ex = torch.cat([
            prior,
            onehot[:, :, None, None].expand(-1, -1, *prior.shape[-2:])
        ], 1)

        s0 = self.stem(torch.cat([x, ex], 1))
        x0 = self.relu(self.bn1(self.conv1(x) + self.extra(ex)))
        x1 = self.l1(self.pool(x0))
        x2 = self.l2(x1)
        x3 = self.l3(x2)
        x4 = self.l4(x3)

        d = self.u4(x4, x3)
        d = self.u3(d, x2)
        d = self.u2(d, x1)
        d = self.u1(d, x0)
        d = self.u0(d, s0)
        return self.head(d)

def load_b1c(weights_path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = RefineNet()
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "net" in sd:
        sd = sd["net"]
    net.load_state_dict(sd, strict=True)
    net.to(device).eval()
    return net, device

def square_crop(img, cx, cy, side, out, interp):
    side = max(float(side), 1.0)
    M = np.array([
        [out / side, 0, out / 2 - cx * out / side],
        [0, out / side, out / 2 - cy * out / side]
    ], np.float32)

    return cv2.warpAffine(
        img, M, (out, out),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

def largest_component(mask):
    mask = (mask > 0).astype(np.uint8)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if len(c) >= 3]
    if not cs:
        return np.zeros_like(mask)
    c = max(cs, key=cv2.contourArea)
    out = np.zeros_like(mask)
    cv2.fillPoly(out, [c.reshape(-1, 2)], 1)
    return out

@torch.no_grad()
def refine_b1c(
    image_bgr,
    prior_mask,
    class_name,
    net,
    device,
    min_area=MIN_AREA,
    input_size=INPUT_SIZE,
    context=CTX_IN,
    threshold=0.5,
):
    """
    image_bgr : original OpenCV BGR image, HxWx3
    prior_mask: detector mask in original-image coordinates, HxW
    class_name: one of ORDER

    Returns:
        refined binary mask, HxW uint8

    B1-C is applied only to M/L predictions:
        predicted mask area >= 128^2.
    """
    if class_name not in ORDER:
        raise ValueError(f"class_name must be one of {ORDER}")

    H, W = image_bgr.shape[:2]
    prior_bin = (np.asarray(prior_mask) > 0.5).astype(np.uint8)

    if prior_bin.shape != (H, W):
        raise ValueError("prior_mask must have the same HxW as image_bgr")

    if int(prior_bin.sum()) < int(min_area):
        return prior_bin.copy()

    ys, xs = np.nonzero(prior_bin)
    if len(xs) == 0:
        return prior_bin.copy()

    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1

    side = max(x1 - x0, y1 - y0, 8) * float(context)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    rgb_crop = square_crop(image_bgr, cx, cy, side, input_size, cv2.INTER_LINEAR)
    pr_crop = square_crop(prior_bin.astype(np.float32), cx, cy, side, input_size, cv2.INTER_LINEAR)

    # Original training/inference code uses OpenCV BGR input, then converts BGR -> RGB.
    t_im = (
        torch.from_numpy(rgb_crop[..., ::-1].copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float() / 255.0
    )
    t_pr = torch.from_numpy(pr_crop).unsqueeze(0).unsqueeze(0).float()
    cls_idx = ORDER.index(class_name)
    t_oh = F.one_hot(torch.tensor([cls_idx]), num_classes=6).float()

    t_im = t_im.to(device)
    t_pr = t_pr.to(device)
    t_oh = t_oh.to(device)

    prob = torch.sigmoid(net(t_im, t_pr, t_oh))[0, 0].cpu().numpy()

    s = input_size / float(side)
    M = np.array([
        [s, 0, input_size / 2 - cx * s],
        [0, s, input_size / 2 - cy * s]
    ], np.float32)

    back = cv2.warpAffine(
        prob, M, (W, H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    refined = (back > threshold).astype(np.uint8)
    refined = largest_component(refined)

    # Fallback if refiner returns nothing.
    if refined.sum() == 0:
        return prior_bin.copy()

    return refined

def polygon_to_mask(polygon, H, W):
    mask = np.zeros((H, W), np.uint8)
    pts = np.asarray(polygon, np.float32).reshape(-1, 2)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask

# ------------------------------------------------------------------
# Example
# ------------------------------------------------------------------
#
# net, device = load_b1c("refine_b1c_256.pt")
#
# image_bgr = cv2.imread("example.jpg")
# prior_mask = ...   # S4/YOLO mask, original-image coordinates
#
# refined = refine_b1c(
#     image_bgr=image_bgr,
#     prior_mask=prior_mask,
#     class_name="dent",
#     net=net,
#     device=device,
# )
#
# cv2.imwrite("refined_mask.png", refined * 255)
