# -*- coding: utf-8 -*-
"""학습 노트북 생성기 — notebooks/CarDD_03_파인튜닝.ipynb

원칙
  - 데이터: CarDD 공식 배포본. 로컬에서 공식본과 대조를 마친 묶음을 드라이브에서 풀거나(A),
            공식 zip 에서 직접 받는다(B). 어느 쪽이든 파일별 CRC32 로 검증한다.
  - 가중치: Ultralytics 공식 COCO 사전학습본에서 출발해 공식 분할로 우리가 학습한다.
            제3자 CarDD 가중치는 쓰지 않는다.
  - 테스트셋: 노트북에서 평가하지 않는다. 가중치를 받아 로컬 평가 도구로 한 번만 잰다.
"""
import json, io, os

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.splitlines(True)}
C = []

C.append(md(u"""# CarDD 학습 — 우리 데이터 · 우리 가중치

## 원칙

| | |
|---|---|
| **데이터** | CarDD 공식 배포본. 파일마다 공식 체크섬(CRC32)과 대조한다 |
| **분할** | 논문 공식 분할 그대로 — train 2,816 · val 810 · test 374 |
| **출발 가중치** | Ultralytics 공식 COCO 사전학습본 (`yolov8s-seg.pt`). 논문도 COCO 사전학습에서 출발했다 |
| **CarDD 학습** | 전부 여기서 우리가 한다. 제3자가 CarDD 로 학습한 가중치는 쓰지 않는다 |
| **테스트셋** | 여기서 평가하지 않는다. 가중치를 로컬로 옮겨 평가 도구로 **한 번만** 잰다 |

## 실행 계획 (실행 전에 정함)

| 실행 | 설정 | 목적 |
|---|---|---|
| **R0-a** | YOLOv8s-seg · 640 · seed 42 | 우리 Baseline |
| **R0-b** | 같은 설정 · seed 7 | 학습 노이즈 측정 — 시드만 바꿨을 때의 흔들림 |
| **R1** | 1024 · seed 42 | 작은 손상 미탐 겨냥 |

R1 과 R0 의 차이가 R0-a 와 R0-b 의 차이보다 작으면 개선으로 보지 않는다.

## 시작 전

- `런타임 → 런타임 유형 변경 → GPU`
- 결과는 드라이브 `내 드라이브/캡디/runs/` 에 저장된다. 세션이 끊겨도 다시 실행하면 이어서 학습한다.
"""))

C.append(md(u"## 1. 환경"))
C.append(code(u'''import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음 — 런타임을 GPU 로 바꿀 것")
if torch.cuda.is_available():
    print("VRAM: %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
'''))
C.append(code(u'''!pip install -q ultralytics
import ultralytics; print("ultralytics", ultralytics.__version__)
'''))
C.append(code(u'''from google.colab import drive
drive.mount('/content/drive')
import os
OUT  = '/content/drive/MyDrive/캡디/runs'      # 학습 결과 (드라이브 — 세션이 끊겨도 남음)
DATA = '/content/cardd'                          # 데이터 (로컬 디스크 — 빠름)
os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)
print(OUT); print(DATA)
'''))

C.append(md(u"""## 2. 데이터 준비

두 가지 방법 중 되는 쪽을 쓴다. **아래 셀 세 개를 순서대로 실행하면 알아서 고른다.**

| | 방법 | 비고 |
|---|---|---|
| **A (권장)** | 내 드라이브 `캡디/CarDD_data.zip` 에서 푼다 | 로컬 PC 에서 공식본과 바이트 단위로 대조를 마친 데이터를 묶은 것 (`src/data/pack_for_colab.py`). 파일별 CRC32 목록이 들어 있어 풀 때 다시 대조한다 |
| B | 공식 zip 에서 직접 받는다 | 공식 zip 은 저자의 구글 드라이브에 있어서 받는 사람이 몰리면 **Quota exceeded** 로 막힌다 |

A 의 파일이 드라이브에 있으면 A, 없으면 B 로 간다."""))

C.append(code(u'''import json, zipfile, shutil, zlib
EXPECT = {"train": 2816, "val": 810, "test": 374}
BUNDLE = "/content/drive/MyDrive/캡디/CarDD_data.zip"
READY = False
if os.path.exists(BUNDLE):
    local = "/content/CarDD_data.zip"
    if not (os.path.exists(local) and os.path.getsize(local) == os.path.getsize(BUNDLE)):
        print("드라이브에서 복사 중 (%.1f GB) ..." % (os.path.getsize(BUNDLE) / 1e9)); shutil.copy(BUNDLE, local)
    with zipfile.ZipFile(local) as z:
        z.extractall(DATA)
        man = json.loads(z.read("manifest.json"))
    bad = 0
    for arc, crc in man.items():
        c = 0
        with open(os.path.join(DATA, arc), "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): c = zlib.crc32(b, c)
        bad += (c & 0xFFFFFFFF) != crc
    print("체크섬 대조: %d개 중 불일치 %d" % (len(man), bad))
    READY = bad == 0
    for sp in EXPECT:
        n = len([f for f in os.listdir(os.path.join(DATA, "images", sp)) if f.endswith(".jpg")])
        print("%-5s %d장 (논문 %d) -> %s" % (sp, n, EXPECT[sp], "일치" if n == EXPECT[sp] else "확인 필요"))
        READY &= n == EXPECT[sp]
    print("방법 A 완료 — 다음 셀 두 개는 실행해도 건너뛴다" if READY else "방법 A 실패 — 위 메시지 확인")
else:
    print("드라이브에 %s 가 없음 -> 방법 B (공식 zip) 로 간다" % BUNDLE)
'''))
C.append(code(u'''import re, struct, subprocess, sys, time, zlib
FILE_ID = "1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx"
_TMP = "/content/_chunk.bin"; _url = None

def _fresh_url():
    h = subprocess.run(["curl", "-sL", "https://drive.usercontent.google.com/download?id=%s&export=download" % FILE_ID],
                       capture_output=True).stdout.decode("utf-8", "replace")
    m = re.search(r'name="uuid" value="([^"]+)"', h)
    if not m: raise RuntimeError("Drive 토큰을 찾지 못함")
    return "https://drive.usercontent.google.com/download?id=%s&export=download&confirm=t&uuid=%s" % (FILE_ID, m.group(1))

def grab(a, b, retry=4):
    global _url
    if _url is None: _url = _fresh_url()
    for _ in range(retry):
        r = subprocess.run(["curl", "-s", "-r", "%d-%d" % (a, b), _url, "-o", _TMP], capture_output=True)
        if r.returncode == 0 and os.path.exists(_TMP) and os.path.getsize(_TMP) == b - a + 1:
            return open(_TMP, "rb").read()
        _url = _fresh_url(); time.sleep(2)
    head = open(_TMP, "rb").read(3000).decode("utf-8", "replace") if os.path.exists(_TMP) else ""
    why = "Google Drive 다운로드 할당량 초과 (Quota exceeded) — 방법 A 를 쓸 것" if "Quota exceeded" in head else "원인 불명"
    raise RuntimeError("구간 %d~%d 실패: %s" % (a, b, why))

def total_size():
    global _url
    if _url is None: _url = _fresh_url()
    out = subprocess.run(["curl", "-s", "-r", "0-0", "-D", "-", _url, "-o", os.devnull], capture_output=True).stdout.decode()
    return int(re.search(r"[Cc]ontent-[Rr]ange:\\s*bytes\\s+\\d+-\\d+/(\\d+)", out).group(1))

def central_directory():
    size = total_size(); tail = grab(size - 66000, size - 1)
    j = tail.rfind(b"PK\\x06\\x07"); z64 = struct.unpack("<Q", tail[j+8:j+16])[0]
    rec = grab(z64, z64 + 55)
    cdsz = struct.unpack("<Q", rec[40:48])[0]; cdoff = struct.unpack("<Q", rec[48:56])[0]
    cd = grab(cdoff, cdoff + cdsz - 1); ents, p = [], 0
    while p < len(cd) - 4 and cd[p:p+4] == b"PK\\x01\\x02":
        meth = struct.unpack("<H", cd[p+10:p+12])[0]; crc = struct.unpack("<I", cd[p+16:p+20])[0]
        csz = struct.unpack("<I", cd[p+20:p+24])[0]; usz = struct.unpack("<I", cd[p+24:p+28])[0]
        nlen = struct.unpack("<H", cd[p+28:p+30])[0]; elen = struct.unpack("<H", cd[p+30:p+32])[0]
        clen = struct.unpack("<H", cd[p+32:p+34])[0]; lho = struct.unpack("<I", cd[p+42:p+46])[0]
        name = cd[p+46:p+46+nlen].decode("utf-8", "replace"); extra = cd[p+46+nlen:p+46+nlen+elen]
        if 0xFFFFFFFF in (csz, usz, lho):
            q = 0
            while q < len(extra) - 3:
                hid, hsz = struct.unpack("<HH", extra[q:q+4]); off = q + 4
                if hid == 0x0001:
                    if usz == 0xFFFFFFFF: usz = struct.unpack("<Q", extra[off:off+8])[0]; off += 8
                    if csz == 0xFFFFFFFF: csz = struct.unpack("<Q", extra[off:off+8])[0]; off += 8
                    if lho == 0xFFFFFFFF: lho = struct.unpack("<Q", extra[off:off+8])[0]
                    break
                q += 4 + hsz
        ents.append(dict(name=name, off=lho, csz=csz, usz=usz, crc=crc, meth=meth))
        p += 46 + nlen + elen + clen
    return ents

def extract(sel, dst):
    """sel(항목 목록)을 연속 구간으로 받아 dst 에 풀고 체크섬을 확인한다. 이미 맞는 파일은 건너뛴다."""
    os.makedirs(dst, exist_ok=True)
    def crc_of(p):
        c = 0
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): c = zlib.crc32(b, c)
        return c & 0xFFFFFFFF
    todo = [e for e in sorted(sel, key=lambda e: e["off"])
            if not (os.path.exists(os.path.join(dst, os.path.basename(e["name"])))
                    and crc_of(os.path.join(dst, os.path.basename(e["name"]))) == e["crc"])]
    if not todo: return len(sel), 0
    lo = todo[0]["off"]; hi = todo[-1]["off"] + 30 + 300 + todo[-1]["csz"]
    buf = bytearray(); cur = lo; CH = 32 * 1024 * 1024; t0 = time.time()
    while cur <= hi:
        end = min(cur + CH - 1, hi); buf += grab(cur, end); cur = end + 1
        sys.stdout.write("\\r   %.0f / %.0f MB (%.0f초)" % (len(buf)/1e6, (hi-lo)/1e6, time.time()-t0)); sys.stdout.flush()
    print(); ok = bad = 0
    for e in todo:
        q = e["off"] - lo
        nl = struct.unpack("<H", buf[q+26:q+28])[0]; el = struct.unpack("<H", buf[q+28:q+30])[0]
        raw = bytes(buf[q+30+nl+el : q+30+nl+el+e["csz"]])
        d = raw if e["meth"] == 0 else zlib.decompress(raw, -15)
        if (zlib.crc32(d) & 0xFFFFFFFF) != e["crc"]: bad += 1; continue
        open(os.path.join(dst, os.path.basename(e["name"])), "wb").write(d); ok += 1
    return len(sel) - len(todo) + ok, bad

print("방법 B 함수 준비됨")
'''))

C.append(code(u'''if READY:
    print("방법 A 로 준비 완료 — 건너뜀")
else:
    ENTS = central_directory()
    print("공식 zip 항목", len(ENTS))
    P = "CarDD_release/CarDD_COCO/"
    ann = [e for e in ENTS if e["name"].startswith(P + "annotations/") and not e["name"].endswith("/")]
    print("어노테이션:", extract(ann, os.path.join(DATA, "annotations")))
    for sp in EXPECT:
        sel = [e for e in ENTS if e["name"].startswith(P + "%s2017/" % sp) and e["name"].lower().endswith(".jpg")]
        n, bad = extract(sel, os.path.join(DATA, "images", sp))
        print("%-5s %d장 (논문 %d) · 체크섬 실패 %d  -> %s" % (sp, n, EXPECT[sp], bad,
              "일치" if n == EXPECT[sp] and bad == 0 else "확인 필요"))
'''))

C.append(md(u"""## 3. COCO → YOLO 라벨 변환

저장소 `src/data/convert.py` 와 같은 규칙. 클래스 번호는 논문 순서 그대로 쓴다.
변환 뒤 인스턴스 수가 논문 분할과 맞는지 확인한다 (train 6,211 · val 1,744 · test 785)."""))
C.append(code(u'''import json, numpy as np
ORDER = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
EXP_INST = {"train": 6211, "val": 1744, "test": 785}
for sp in EXPECT:
    j = json.load(open(os.path.join(DATA, "annotations", "instances_%s2017.json" % sp), encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in j["categories"]}
    cls_of = {cid: ORDER.index(n) for cid, n in cats.items()}
    per = {}
    for a in j["annotations"]: per.setdefault(a["image_id"], []).append(a)
    d = os.path.join(DATA, "labels", sp); os.makedirs(d, exist_ok=True)
    n = 0
    for im in j["images"]:
        W, H = im["width"], im["height"]; lines = []
        for a in per.get(im["id"], []):
            seg = max(a["segmentation"], key=len)
            xs = np.clip(np.array(seg[0::2], float) / W, 0, 1); ys = np.clip(np.array(seg[1::2], float) / H, 0, 1)
            lines.append("%d " % cls_of[a["category_id"]] + " ".join("%.6f %.6f" % t for t in zip(xs, ys))); n += 1
        open(os.path.join(d, im["file_name"].replace(".jpg", ".txt")), "w").write("\\n".join(lines))
    print("%-5s 라벨 %d개 · 인스턴스 %d (논문 분할 %d) -> %s" % (sp, len(j["images"]), n, EXP_INST[sp],
          "일치" if n == EXP_INST[sp] else "확인 필요"))

YML = os.path.join(DATA, "dataset.yaml")
with open(YML, "w", encoding="utf-8") as f:
    f.write("path: %s\\ntrain: images/train\\nval: images/val\\ntest: images/test\\n\\nnames:\\n" % DATA)
    for i, n in enumerate(ORDER): f.write("  %d: %s\\n" % (i, n))
print(open(YML, encoding="utf-8").read())
'''))

C.append(md(u"""## 4. 학습

같은 함수로 세 실행을 돌린다. 세션이 끊겼다가 다시 실행하면 마지막 저장 지점에서 이어간다.

| 공통 설정 | 값 | 이유 |
|---|---|---|
| 출발 가중치 | `yolov8s-seg.pt` (COCO) | 초기 분석의 YOLOv8 과 같은 계열. 논문도 COCO 사전학습에서 출발 |
| epochs | 100 | 조기 종료(patience 20)에 맡긴다 |
| batch | -1 | GPU 메모리에 맞춰 자동 |
| save_period | -1 | 중간 체크포인트(epoch10.pt…)는 안 남김 — 드라이브 용량 때문. last.pt 는 매 에폭 저장되므로 이어서 학습은 그대로 됨 |

**각 실행은 수 시간 걸린다.** 무료 Colab 은 한 세션이 12시간을 넘지 못하고 그 전에 끊기기도 한다.
끊기면 1~3 절을 다시 실행한 뒤(데이터는 이미 받은 것을 건너뛴다) 같은 학습 셀을 다시 실행하면 이어진다."""))
C.append(code(u'''from ultralytics import YOLO
import glob, shutil

def train_run(name, imgsz, seed, epochs=100, batch=-1, model="yolov8s-seg.pt", **extra):
    run_dir = os.path.join(OUT, name)
    last = os.path.join(run_dir, "weights", "last.pt")
    out = os.path.join(OUT, "cardd_%s.pt" % name)
    if os.path.exists(out):
        print(name, "— 이미 끝난 실행:", out); return run_dir
    if os.path.exists(last):
        print(name, "— 저장된 지점에서 이어서 학습"); YOLO(last).train(resume=True)
    else:
        YOLO(model).train(data=YML, imgsz=imgsz, epochs=epochs, patience=20, batch=batch,
                                     seed=seed, deterministic=True, save_period=-1,
                                     project=OUT, name=name, exist_ok=True, **{"plots": True, **extra})
    best = os.path.join(run_dir, "weights", "best.pt")
    shutil.copy2(best, out); print("가중치 저장:", out)
    return run_dir
'''))
C.append(code(u'''# R0-a — 우리 Baseline
train_run("v8s_640_s42", imgsz=640, seed=42)
'''))
C.append(code(u'''# R0-b — 학습 노이즈 측정 (시드만 다름)
train_run("v8s_640_s7", imgsz=640, seed=7)
'''))
C.append(code(u'''# R1 — 입력 해상도 1024 (작은 손상 미탐 겨냥)
# batch 는 R0-a 가 T4 에서 자동으로 잡은 13 에 고정 (GPU 가 바뀌어도 조건이 같도록)
train_run("v8s_1024_s42", imgsz=1024, seed=42, batch=13)
'''))

C.append(md(u"""### R1 이후 후보 (2026-09-29 추가)

R1 결과: 작은 손상은 개선 없음, crack AP 만 +3.0 (val 기준 통과, test 노이즈 이내).
아래는 모두 batch 13 고정, 바꾸는 값 하나씩. T4 는 메모리가 모자랄 수 있으니 L4 이상 권장.

| 셀 | 바꾸는 것 | 목적 | 예상 시간 |
|---|---|---|---|
| R1-b | 1024 · seed 7 | crack +3.0 이 시드 운인지 확인 | A100 약 2~3시간 |
| R3 | 640 · multi_scale 0.5 | 논문 Table II 의 multi-scale 방향 (A) | T4 기준 약 3시간 |
| R6 | 640 · mask_ratio 2 | 마스크 경계 (B) | T4 기준 약 3.5~4시간 |"""))
C.append(code(u'''# R1-b — 1024 에서 시드만 바꿈 (crack 효과 재현 확인)   [보류 2026-09-29]
train_run("v8s_1024_s7", imgsz=1024, seed=7, batch=13)
'''))
C.append(code(u'''# R3 — 640 유지 + 배치마다 크기를 0.5~1.5 배로 바꿈
train_run("v8s_640_s42_ms05", imgsz=640, seed=42, batch=13, multi_scale=0.5)
'''))
C.append(code(u'''# R6 — 640 유지 + 마스크 해상도 2 배 (mask_ratio 4 -> 2)   [보류 2026-09-29: 근거 약함]
train_run("v8s_640_s42_mr2", imgsz=640, seed=42, batch=13, mask_ratio=2)
'''))
C.append(code(u'''# R4 — 모델 크기만 s -> m (COCO 사전학습 yolov8m-seg.pt). 나머지는 R0-a 와 같음
train_run("v8m_640_s42", imgsz=640, seed=42, batch=13, model="yolov8m-seg.pt")
'''))
C.append(md(u"""### R5 — focal loss (2026-09-30 추가)

논문 DCN+ 의 핵심 기법. 논문 표 III 에서 focal loss 로 작은 손상 AP(APS) 가 19.7 -> 33.2 로 올랐다.
우리 E2 는 전체 AP 는 DCN+ 와 같은 수준(56.7 vs 57.0)이지만 APS 가 10.4 vs 34.6 으로 크게 뒤진다.

Ultralytics 8.4 에는 YOLO 학습용 focal loss 설정값이 없어서, 분류 손실(BCE)만 focal 로 바꿔 끼운다.
값은 논문 표 III 최적값 **γ=2.0, α=0.5**. 나머지는 R0-a 와 같다 (640, seed 42, batch 13).
로컬에서 1 에폭 시험으로 손실 함수가 실제로 바뀌는 것을 확인했다 (v8SegmentationLoss.bce = FocalBCE).

**세션이 끊겨 이어서 학습할 때도 이 셀을 다시 실행하면 된다** (교체 코드가 셀 안에 있다)."""))
C.append(code(u'''# R5 — focal loss (γ=2.0, α=0.5). 분류 손실만 바꾸고 나머지는 R0-a 와 같음
import torch.nn as nn, torch.nn.functional as F
import ultralytics.utils.loss as UL

class FocalBCE(nn.Module):
    """칸마다 손실을 돌려주는 focal BCE (YOLO 분류 손실 자리에 들어감)."""
    def __init__(self, gamma=2.0, alpha=0.5):
        super().__init__(); self.gamma, self.alpha = gamma, alpha
    def forward(self, pred, label):
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
        p = pred.sigmoid(); p_t = label * p + (1 - label) * (1 - p)
        loss = loss * (1.0 - p_t) ** self.gamma
        if self.alpha > 0:
            loss = loss * (label * self.alpha + (1 - label) * (1 - self.alpha))
        return loss

if not hasattr(UL.v8DetectionLoss, "_orig_init"):
    UL.v8DetectionLoss._orig_init = UL.v8DetectionLoss.__init__
def _focal_init(self, *a, **k):
    UL.v8DetectionLoss._orig_init(self, *a, **k); self.bce = FocalBCE(2.0, 0.5)
UL.v8DetectionLoss.__init__ = _focal_init
try:
    train_run("v8s_640_s42_focal", imgsz=640, seed=42, batch=13)
finally:
    UL.v8DetectionLoss.__init__ = UL.v8DetectionLoss._orig_init   # 다른 셀에 영향 없게 되돌림
'''))

C.append(md(u"""### C1 — 커리큘럼 러닝 (2026-10-01 추가, 피드백)

피드백: 앙상블 E2 는 튜닝이지 작은 손상 문제의 근본 해결이 아니다 → 작은 손상을 겨냥한 학습, 커리큘럼 러닝을 해 볼 것.
val 크기 구간별 AP 로 확인해 보니 E2 의 이득은 대부분 128²~256² 에서 나왔고 64² 미만은 거의 그대로였다.

사진을 **그 사진에서 가장 작은 손상의 면적**으로 나눠 쉬운 사진부터 더해 간다. 라벨은 지우지 않는다.

| 단계 | 새로 더하는 사진 | 누적 train | 에폭 |
|---|---|---|---|
| s1 | 모든 손상 ≥ 128² | 1,580장 | 20 |
| s2 | 가장 작은 손상 64²~128² | 2,139장 | 20 |
| s3 | 가장 작은 손상 32²~64² | 2,584장 | 20 |
| s4 | 가장 작은 손상 < 32² (전체) | 2,816장 | 40 |

**R0-a 와 맞춘 것** (R0-a 체크포인트에서 확인): `optimizer=auto` 가 실제로 고른 AdamW · 학습률 0.001 → 1e-5 직선 감소를
100 에폭 전체에 걸쳐 그대로 이어 받음 · 워밍업은 s1 에만 · mosaic 끄기는 전체 마지막 10 에폭에만 · v8s 640 batch 13 seed 42.
**다른 것**: 단계가 바뀔 때 AdamW 내부 상태가 새로 시작함. 최종 가중치는 s4 안에서 가장 좋은 에폭.

판정 기준 (결과 보기 전에 고정): val **AP <64²** 와 **AP 64²~128²** 가 학습 노이즈와 짝지은 부트스트랩 2σ 를 모두 넘고,
AP ≥128² 가 악화되지 않을 것 (`src/experiments/judge_size.py`).

시간은 R0-a 의 약 85~90% (앞 단계는 사진이 적음). 끊기면 이 셀을 다시 실행하면 끝난 단계는 건너뛰고 이어간다.
끝나면 드라이브 `캡디/runs/cardd_v8s_640_s42_cl.pt` 를 로컬 `models/` 로 옮긴다."""))
_cl_src = io.open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "src", "experiments", "curriculum.py"), encoding="utf-8").read()
_cl_src = _cl_src.split('\nif __name__ == "__main__":')[0].rstrip()
C.append(code(u"# C1 — 커리큘럼 러닝 20/20/20/40 (src/experiments/curriculum.py 와 같은 코드)\n" + _cl_src + u'''


curriculum_run("v8s_640_s42_cl", DATA, OUT, os.path.join(DATA, "annotations", "instances_train2017.json"), ORDER)
'''))

C.append(md(u"""### P2 — 작은 손상용 검출층 + 마스크 해상도 2배 (2026-10-05 추가)

C1 커리큘럼 결과: val AP <64² +2.1, 64²~128² −5.2 — 둘 다 노이즈 이내, 개선 없음.

**원인 진단 (R0-a, val)**: 64² 미만 손상은 박스로는 찾는데(AP50 박스 34.5 / 마스크 35.2) 엄격한 기준에서 마스크가 무너진다
(32²~64² 박스 AP 20.9 / 마스크 AP 12.4). 640 입력의 마스크가 160×160 이라 32² 미만 손상은 마스크에서 4px 남짓이다.

YOLOv8-seg 는 마스크 재료(프로토타입)를 가장 촘촘한 층에서 만든다. P2(stride 4) 층을 붙이면
**검출층이 8 → 4 로 촘촘해지고 마스크도 160 → 320 으로 두 배**가 된다 (로컬에서 모델을 만들어 확인).

| | v8s-seg (R0-a) | v8s-seg-P2 |
|---|---|---|
| 파라미터 / 연산량 | 1,182만 / 40.3 GFLOPs | 1,125만 / 77.8 GFLOPs |
| 마스크 (640 입력) | 160×160 | 320×320 |

설정: Ultralytics 에 세그멘테이션용 P2 설정이 없어 검출용 `yolov8-p2.yaml` 의 Detect 를 Segment 로 바꿔 만든다.
COCO `yolov8s-seg.pt` 에서 이름·모양이 같은 219/513 항목을 가져온다 (새 P2 부분은 처음부터 학습).
**mask_ratio 2** — 정답 마스크도 320 으로 만들어야 고해상도로 배운다 (구조상 필요한 값, 튜닝 아님).
학습 중 검증기가 '마스크 = 입력/4' 로 고정 가정하는 두 곳만 이 셀 안에서 고쳐 쓰고 끝나면 되돌린다
(로컬에서 R0-a 로 확인: 고친 검증기를 factor 4 로 돌리면 원래와 값이 완전히 같음).
나머지는 R0-a 와 같다 (AdamW lr 0.001, 640, batch 13, seed 42, 100 에폭).

**실행 순서: 1~3절 → 4절 첫 셀(`train_run` 정의) → 이 아래 P2 셀.** (C1·C2 셀은 필요한 함수를 셀 안에 다 담고 있어 4절 첫 셀이 없어도 된다.)

**L4 · G4 · A100 권장** (연산량 약 2배, T4 는 메모리가 모자랄 수 있음). 시간은 같은 GPU 에서 R0-a 의 약 1.5~2배로 예상.
판정은 C1 과 같은 기준 (`judge_size.py`, AP <64² · AP 64²~128²).
끝나면 드라이브 `캡디/runs/cardd_v8s_p2_640_s42.pt` 를 로컬 `models/` 로 옮긴다."""))
_p2_src = io.open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "src", "experiments", "p2_seg.py"), encoding="utf-8").read()
_p2_src = _p2_src.split('\nif __name__ == "__main__":')[0].rstrip()
C.append(code(u"# P2 — YOLOv8s-seg + P2 (src/experiments/p2_seg.py 와 같은 코드)\n"
              u"# ※ 4절 첫 셀(train_run 정의)을 먼저 실행해야 한다\n" + _p2_src + u'''


assert "train_run" in globals(), "4절 첫 셀(train_run 을 정의하는 셀)을 먼저 실행하세요"
P2_YAML = make_p2_yaml(DATA)
patch_validator()
try:
    train_run("v8s_p2_640_s42", imgsz=640, seed=42, batch=13, model=P2_YAML, plots=False, **P2_ARGS)
finally:
    unpatch_validator()   # 다른 셀에 영향 없게 되돌림
'''))

C.append(md(u"""### C2 — 어려운 사진 비중을 점점 키우는 커리큘럼 (2026-10-05 추가)

**C1 이 실패한 이유 (C1·R0-a 체크포인트의 에폭별 기록)**: 어려운 사진을 늦게 넣어 덜 봤다 (가장 작은 손상 <32² 사진 40회, R0-a 100회).
전체 사진이 들어간 61 에폭에 val mask mAP 가 이미 R0-a 보다 4.3 낮았고 (51.8 vs 56.1) 끝까지 따라잡지 못했다 (100 에폭 55.1 vs 57.0).

C2 는 **처음부터 전체 사진**을 넣고, 단계마다 어려운 사진만 반복해 넣어 비중을 키운다. 사진 난이도 = 그 사진에서 가장 작은 손상의 면적.

| 단계 (각 20 에폭) | E ≥128² (1,580장) | M1 64²~128² (559) | M2 32²~64² (445) | H <32² (232) | 한 에폭 사진 수 |
|---|---|---|---|---|---|
| s1 | ×1 | ×1 | ×1 | ×1 | 2,816 |
| s2 | ×1 | ×1 | ×1 | ×2 | 3,048 |
| s3 | ×1 | ×1 | ×2 | ×3 | 3,725 |
| s4 | ×1 | ×2 | ×2 | ×3 | 4,284 |

- 총 80 에폭 = 사진 노출 277,460회로 **R0-a(281,600회)의 98.5% — 업데이트 횟수를 R0-a 와 맞춤**
- 사진당 노출: E 80회 · M1 100회 · M2 120회 · H 180회 (R0-a 전부 100회) → "작은 것은 크게, 큰 것은 작게"
- 학습률은 80 에폭에 걸쳐 0.001 → 1e-5 직선 (R0-a 와 같은 모양), 워밍업은 s1 만, mosaic 끄기는 마지막 10 에폭
- 같은 사진이 목록에 여러 번 들어가도 Ultralytics 가 그대로 반복해 쓰는 것을 로컬에서 확인 (s4 데이터셋 길이 4,284)

판정은 C1·P2 와 같은 기준. 이 셀은 필요한 함수를 다 담고 있어 1~3절만 실행하면 된다.
끝나면 드라이브 `캡디/runs/cardd_v8s_640_s42_cl2.pt` 를 로컬 `models/` 로 옮긴다."""))
C.append(code(u"# C2 — 어려운 사진 비중을 점점 키우는 커리큘럼 (src/experiments/curriculum.py 와 같은 코드)\n" + _cl_src + u'''


curriculum_run("v8s_640_s42_cl2", DATA, OUT, os.path.join(DATA, "annotations", "instances_train2017.json"), ORDER,
               stages=CL2_STAGES, expect=CL2_EXPECT, sub="curriculum_cl2")
'''))

C.append(md(u"""## 5. 검증셋으로 비교

**테스트셋은 여기서 보지 않는다.** 검증셋(810장)만으로 세 실행을 비교하고,
R0-a 와 R0-b 의 차이를 학습 노이즈로 삼는다."""))
C.append(code(u'''rows = {}
for name, sz in [("v8s_640_s42", 640), ("v8s_640_s7", 640), ("v8s_1024_s42", 1024)]:
    w = os.path.join(OUT, "cardd_%s.pt" % name)
    if not os.path.exists(w): print(name, "— 아직 없음"); continue
    v = YOLO(w).val(data=YML, split="val", imgsz=sz, verbose=False)
    rows[name] = dict(mask_map=v.seg.map * 100, box_map=v.box.map * 100,
                      per_class={ORDER[i]: v.seg.maps[i] * 100 for i in range(len(ORDER))})
print("%-16s %10s %10s" % ("실행", "mask mAP", "box mAP"))
for n, r in rows.items(): print("%-16s %10.2f %10.2f" % (n, r["mask_map"], r["box_map"]))
if "v8s_640_s42" in rows and "v8s_640_s7" in rows:
    noise = abs(rows["v8s_640_s42"]["mask_map"] - rows["v8s_640_s7"]["mask_map"])
    print("\\n학습 노이즈 (시드 차이): %.2f" % noise)
    if "v8s_1024_s42" in rows:
        d = rows["v8s_1024_s42"]["mask_map"] - rows["v8s_640_s42"]["mask_map"]
        print("R1 - R0 = %+.2f  -> %s" % (d, "노이즈보다 큼" if abs(d) > noise else "노이즈 범위 — 개선으로 보지 않음"))
print("\\n클래스별 mask AP")
print("%-14s" % "" + "".join("%16s" % n for n in rows))
for c in ORDER: print("%-14s" % c + "".join("%16.1f" % rows[n]["per_class"][c] for n in rows))
json.dump(rows, open(os.path.join(OUT, "val_summary.json"), "w"), ensure_ascii=False, indent=1)
'''))

C.append(md(u"""## 6. 다음

드라이브 `캡디/runs/` 의 `cardd_*.pt` 를 로컬 저장소 `models/` 로 옮긴다.
로컬에서 같은 평가 도구로 판정 단계 지표까지 재고, 테스트셋은 그때 한 번만 평가한다.

```
python src/experiments/cache_preds.py val 640 --weights cardd_v8s_640_s42
python src/experiments/cache_preds.py test 640 --weights cardd_v8s_640_s42
```"""))

nb = {"cells": C,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CarDD_03_파인튜닝.ipynb")
with io.open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("생성:", out, "·", len(C), "셀")
