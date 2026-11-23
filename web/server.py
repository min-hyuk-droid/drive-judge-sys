# -*- coding: utf-8 -*-
"""운행 판정 웹 서버 — 파이썬 기본 라이브러리만 씀 (설치 필요 없음)

실행  python -I web/server.py            → 브라우저에서 http://localhost:8000
API   POST /api/analyze  {"image": dataURL}             → 검출 + 부위 인식 (수 초) + 질문 없는 판정
      POST /api/judge    {"id": ..., "answers": {...}}  → 같은 사진을 운전자 답으로 다시 판정 (빠름, 모델 다시 안 돌림)
      GET  /api/samples                                 → 시연용 예시 사진 목록
판정  src/decision/judge.py (v3) 를 그대로 부름. 카드 축척은 안 씀 (11/19 결정 — 크기는 운전자 질문).
개인정보  올린 사진은 메모리에서만 쓰고 디스크에 저장하지 않음. 최근 20장 분석 결과만 메모리에 두고 오래된 것부터 지움.
"""
import base64, json, os, sys, threading, time, uuid, collections, mimetypes
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, unquote
import numpy as np, cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "src", "decision"))
import run_photo as rp  # noqa: E402
import judge as J  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
STATIC = os.environ.get("STATIC_DIR") or os.path.join(HERE, "static")   # STATIC_DIR: 다른 화면 버전을 띄워 비교할 때
SAMPLES = os.path.join(HERE, "samples.json")
PORT = int(os.environ.get("PORT", 8000))
LOCK = threading.Lock()                 # 모델은 한 번에 한 장씩
SESS = collections.OrderedDict()        # id → 분석 결과 (메모리만)
MAX_SESS = 20


def polys_of(mask_bool, eps=1.5):
    cs, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < 4:
            continue
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(c) >= 3:
            out.append(c.astype(int).tolist())
    return out


def analyze(img):
    t = time.time()
    with LOCK:
        preds = rp.ensemble(rp.member_preds(img))
        if rp.REFINE:
            preds = rp.refine_small(img, preds)
        dp = rp.to_decide_preds(img, preds)
        dp = rp.dedup_dp(dp)               # 11/23 같은 손상이 두 번 잡힌 것 하나로 (판정 영향 없음, run_photo.dedup_dp)
        parts = J.part_preds(img)
    H, W = img.shape[:2]
    sid = uuid.uuid4().hex[:12]
    SESS[sid] = {"dp": dp, "parts": parts, "W": W, "H": H}
    while len(SESS) > MAX_SESS:
        SESS.popitem(last=False)
    shapes = {"damages": [polys_of(mu.decode(p["mask"]).astype(bool)) for p in dp],
              "parts": [{"name": n, "name_ko": J.PART_KO.get(n, n), "conf": round(cf, 3), "polys": polys_of(m)} for n, cf, m in parts]}
    return sid, shapes, round(time.time() - t, 1)


def run_judge(sid, answers):
    s = SESS[sid]
    clean = {}
    for k, v in (answers or {}).items():
        if k == "size":
            clean[k] = v if v in J.SIZES else None
        elif k in J.ASKS:
            clean[k] = True if v is True else False if v is False else None
    return J.judge(s["dp"], s["parts"], s["W"], s["H"], answers=clean)


def decode_image(data_url):
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    arr = np.frombuffer(base64.b64decode(b64), np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("사진을 읽지 못했어요. JPG 나 PNG 파일인지 확인해 주세요.")
    h, w = img.shape[:2]
    if max(h, w) > 2000:                 # 너무 큰 사진은 줄여서 처리 (모델 입력은 어차피 640)
        s = 2000 / max(h, w); img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def load_samples():
    try:
        return json.load(open(SAMPLES, encoding="utf-8"))
    except Exception:
        return []


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        sys.stdout.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def send_json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False, default=float).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers()
        self.wfile.write(b)

    def send_file(self, path):
        if not os.path.isfile(path):
            self.send_error(404); return
        b = open(path, "rb").read()
        ct = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ct.startswith("text/") or ct in ("application/javascript",):
            ct += "; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        p = unquote(urlparse(self.path).path)
        if p in ("/", "/index.html"):
            return self.send_file(os.path.join(STATIC, "index.html"))
        if p.startswith("/static/"):
            f = os.path.normpath(os.path.join(STATIC, p[len("/static/"):]))
            return self.send_file(f) if f.startswith(STATIC) else self.send_error(403)
        if p == "/api/samples":
            return self.send_json([{k: s[k] for k in ("id", "label")} for s in load_samples()])
        if p.startswith("/samples/"):
            sid = p[len("/samples/"):]
            s = next((x for x in load_samples() if x["id"] == sid), None)
            return self.send_file(os.path.join(ROOT, s["path"])) if s else self.send_error(404)
        self.send_error(404)

    def do_POST(self):
        p = urlparse(self.path).path
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 30 * 1024 * 1024:
                return self.send_json({"error": "사진이 너무 커요 (30MB 이하)."}, 413)
            body = json.loads(self.rfile.read(n) or b"{}")
            if p == "/api/analyze":
                img = decode_image(body.get("image", ""))
                sid, shapes, sec = analyze(img)
                res = run_judge(sid, {})
                return self.send_json({"id": sid, "width": img.shape[1], "height": img.shape[0], "seconds": sec,
                                       "shapes": shapes, "result": res})
            if p == "/api/judge":
                sid = body.get("id")
                if sid not in SESS:
                    return self.send_json({"error": "분석 결과가 만료됐어요. 사진을 다시 올려 주세요."}, 410)
                return self.send_json({"id": sid, "result": run_judge(sid, body.get("answers"))})
            self.send_error(404)
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:   # 시연 중 서버가 죽지 않게
            import traceback; traceback.print_exc()
            self.send_json({"error": "분석 중 문제가 생겼어요. 다시 시도해 주세요. (%s)" % type(e).__name__}, 500)


if __name__ == "__main__":
    print("모델 불러오는 중 ...", flush=True)
    warm = np.full((480, 640, 3), 128, np.uint8)
    analyze(warm); SESS.clear()        # 첫 요청이 느리지 않게 미리 한 번 돌림
    print("준비 완료 → http://localhost:%d" % PORT, flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
