# -*- coding: utf-8 -*-
"""운행 판정 웹 서버 — 파이썬 기본 라이브러리만 씀 (설치 필요 없음)

실행  python -I web/server.py            → 브라우저에서 http://localhost:8000
API   POST /api/analyze  {"image": dataURL}             → 검출 + 부위 인식 (수 초) + 질문 없는 판정
      POST /api/sam/preview  {"id", "boxes"}           → 수동 SAM 마스크 미리보기 (판정 변경 없음)
      POST /api/sam/commit   {"id", "preview_id"}      → 마스크 추가 및 재판정
      POST /api/judge    {"id": ..., "answers": {...}}  → 같은 사진을 운전자 답으로 다시 판정 (빠름, 모델 다시 안 돌림)
      POST /api/exclude  {"id", "idx", "excluded", "answers"} 또는 {"id", "reset": true, "answers"}
                                                        → 잘못 잡은 손상을 '손상 아님'으로 빼거나 다시 넣고 재판정 (12/03 기능 A)
      GET  /api/samples                                 → 시연용 예시 사진 목록
판정  src/decision/judge.py (v3) 를 그대로 부름. 카드 축척은 안 씀 (11/19 결정 — 크기는 운전자 질문).
개인정보  올린 사진은 SAM 재추론용 JPEG 바이트로 메모리에만 보관. 최근 20장 후 자동 제거; 디스크에는 저장하지 않음.
"""
import base64, json, os, sys, threading, time, uuid, collections, mimetypes
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, unquote
import numpy as np, cv2
from pycocotools import mask as mu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)  # python -I 실행 시 web/sam_manual.py를 불러오기 위해 필요
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "src", "decision"))
import run_photo as rp  # noqa: E402
import judge as J  # noqa: E402
import sam_manual as SM  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
STATIC = os.environ.get("STATIC_DIR") or os.path.join(HERE, "static")   # STATIC_DIR: 다른 화면 버전을 띄워 비교할 때
SAMPLES = os.path.join(HERE, "samples.json")
PORT = int(os.environ.get("PORT", 8000))
LOCK = threading.Lock()                 # 모델은 한 번에 한 장씩
SESS = collections.OrderedDict()        # id → 분석 결과 (메모리만)
MAX_SESS = 20
SAM_CLASSES = set(J.TYPE_KO)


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


def session_shapes(s):
    """기존 예측과 사용자가 확정한 SAM 마스크를 같은 순서로 출력."""
    return {
        "damages": [polys_of(mu.decode(p["mask"]).astype(bool)) for p in s["dp"]],
        "sources": ["sam" if p.get("manual") else "yolo" for p in s["dp"]],
        "types_ko": [J.TYPE_KO.get(p["cls"], p["cls"]) for p in s["dp"]],   # 뺀 손상은 판정 항목에 없어서 이름을 여기서 줌
        "parts": [{"name": n, "name_ko": J.PART_KO.get(n, n),
                   "conf": round(cf, 3), "polys": polys_of(m)}
                  for n, cf, m in s["parts"]],
    }


def analyze(img):
    t = time.time()
    with LOCK:
        preds = rp.ensemble(rp.member_preds(img))
        if rp.REFINE:
            preds = rp.refine_small(img, preds)
        dp = rp.to_decide_preds(img, preds)
        dp = rp.dedup_dp(dp)
        parts = J.part_preds(img)
        H, W = img.shape[:2]
        sid = uuid.uuid4().hex[:12]
        # 분석 완료된 사진은 별도 업로드 없이 SAM 재분석할 수 있도록 메모리 JPEG로 보유.
        # 디스크에는 저장하지 않으며 최근 20건만 남긴다.
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("이미지를 보관할 수 없어요.")
        SESS[sid] = {"dp": dp, "parts": parts, "W": W, "H": H,
                     "photo_jpg": enc.tobytes(), "pending": None,
                     "excluded": set()}   # 사용자가 '손상 아님'으로 뺀 dp 번호 (dp 에서 지우지 않아 번호가 안 바뀜)
        while len(SESS) > MAX_SESS:
            SESS.popitem(last=False)
        shapes = session_shapes(SESS[sid])
    return sid, shapes, round(time.time() - t, 1)


def preview_sam(sid, raw_boxes):
    """SAM 결과를 미리보기만 한다. /api/sam/commit 전까지 판정 변경 없음."""
    with LOCK:
        s = SESS.get(sid)
        if s is None:
            raise KeyError("분석 결과가 만료됐어요. 사진을 다시 올려 주세요.")
        prompts = SM.validate_prompts(raw_boxes, s["W"], s["H"], SAM_CLASSES,
                                      set(J.PART_KO) | {SM.UNKNOWN_PART_CODE})
        img = cv2.imdecode(np.frombuffer(s["photo_jpg"], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("기존 사진을 다시 읽을 수 없어요.")
        masks = SM.predict_masks(img, prompts)
        out = []
        pending = []
        for prompt, mk in zip(prompts, masks):
            # SAM 결과에는 부위 자동 인식을 사용하지 않고 사용자 선택을 그대로 쓴다.
            chosen_part = prompt["part_override"]
            label = J.PART_KO.get(chosen_part, "부위 미확인")
            out.append({"cls": prompt["cls"], "type_ko": J.TYPE_KO[prompt["cls"]],
                        "polys": polys_of(mk), "pixels": int(mk.sum()),
                        "part": chosen_part, "part_ko": label,
                        "part_source": "manual"})
            pending.append({"cls": prompt["cls"], "mask": mu.encode(np.asfortranarray(mk)),
                            "part_override": chosen_part})
        pid = uuid.uuid4().hex[:12]
        s["pending"] = {"id": pid, "masks": pending}
        return {"id": sid, "preview_id": pid, "previews": out}


def commit_sam(sid, preview_id, answers):
    """확정한 수동 마스크만 기존 YOLO 예측에 추가하고 규칙 판정을 재실행."""
    with LOCK:
        s = SESS.get(sid)
        if s is None:
            raise KeyError("분석 결과가 만료됐어요. 사진을 다시 올려 주세요.")
        pending = s.get("pending")
        if pending is None or not preview_id or pending["id"] != preview_id:
            raise ValueError("미리보기 결과가 만료됐어요. 마스크 미리보기를 다시 눌러 주세요.")
        to_add = []
        # 같은 종류·거의 동일한 영역이 기존 YOLO나 이전 SAM에서 이미 검출되었으면
        # 손상 개수와 판정이 중복 반영되는 것을 방지.
        existing = list(s["dp"])
        excluded = s.get("excluded", set())
        for item in pending["masks"]:
            mk = mu.decode(item["mask"]).astype(bool)
            a = int(mk.sum())
            duplicated = False
            for j, old in enumerate(existing):
                if old["cls"] != item["cls"] or j in excluded:   # 사용자가 뺀 손상과는 중복으로 보지 않음 (빼고 다시 그리기 허용)
                    continue
                om = mu.decode(old["mask"]).astype(bool)
                b = int(om.sum())
                if min(a, b) and (mk & om).sum() / min(a, b) >= 0.80:
                    duplicated = True
                    break
            if not duplicated:
                # 0.0은 'SAM의 손상 종류 신뢰도는 없음'을 뜻한다.
                # judge.py는 manual=True를 사람 확인 입력으로 별도 처리한다.
                manual = {"cls": item["cls"], "conf": 0.0,
                          "mask": item["mask"], "manual": True,
                          "part_override": item["part_override"]}
                to_add.append(manual)
                existing.append(manual)
        if not to_add:
            raise ValueError("선택한 영역이 기존의 같은 종류 손상과 대부분 겹쳐 추가하지 않았어요. 다른 영역을 지정해 주세요.")
        old_dp = s["dp"]
        s["dp"] = existing
        try:
            result = run_judge(sid, answers)
            shapes = session_shapes(s)
        except Exception:
            s["dp"] = old_dp  # 실패하면 기존 분석을 보존
            raise
        s["pending"] = None      # 같은 미리보기의 중복 확정 방지
        return {"id": sid, "added": len(to_add), "result": result,
                "shapes": shapes}


def run_judge(sid, answers):
    s = SESS[sid]
    clean = {}
    for k, v in (answers or {}).items():
        if k == "size":
            clean[k] = v if v in J.SIZES else None
        elif k in J.ASKS:
            clean[k] = True if v is True else False if v is False else None
    # 12/03 기능 A: 사용자가 뺀 손상은 판정에 넣지 않음. 결과 항목에는 원래 dp 번호(idx)를 붙여
    # 화면의 i번째 다각형과 판정 항목이 어긋나지 않게 함 (judge 는 받은 순서대로 items 를 만듦)
    excluded = s.get("excluded", set())
    active = [(i, p) for i, p in enumerate(s["dp"]) if i not in excluded]
    res = J.judge([p for _, p in active], s["parts"], s["W"], s["H"], answers=clean)
    for it, (i, _) in zip(res["items"], active):
        it["idx"] = i
    res["excluded"] = sorted(excluded)
    res["all_excluded"] = bool(s["dp"]) and not active
    if res["all_excluded"] and res["level"] == J.UNDECIDED:
        # 손상을 못 찾은 게 아니라 사용자가 모두 뺀 경우: '다시 찍어 주세요' 대신 상황에 맞는 안내 (운행 가능으로 내리지는 않음)
        res["retake"] = False
        res["summary"] = "찾은 손상을 모두 손상 아님으로 뺐어요. 다른 손상이 있으면 직접 손상 추가로 넣거나 다시 찍어 주세요."
    return res


def set_excluded(sid, idx=None, excluded=True, answers=None, reset=False):
    """12/03 기능 A: 잘못 잡은 손상을 빼거나(excluded=True) 다시 넣고(False) 재판정. reset=True 면 뺀 것을 모두 되돌림.
    모델은 다시 돌리지 않고 저장된 검출(dp)로 판정 규칙만 다시 계산."""
    with LOCK:
        s = SESS.get(sid)
        if s is None:
            raise KeyError("분석 결과가 만료됐어요. 사진을 다시 올려 주세요.")
        ex = s.setdefault("excluded", set())
        if reset:
            ex.clear()
        else:
            if type(idx) is not int or not 0 <= idx < len(s["dp"]):
                raise ValueError("손상 번호가 올바르지 않아요. 화면을 새로 고친 뒤 다시 시도해 주세요.")
            if excluded is True:
                ex.add(idx)
            elif excluded is False:
                ex.discard(idx)
            else:
                raise ValueError("빼기 / 다시 넣기 값이 올바르지 않아요.")
        return {"id": sid, "result": run_judge(sid, answers), "shapes": session_shapes(s)}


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
            return self.send_file(f) if os.path.commonpath([os.path.abspath(f), os.path.abspath(STATIC)]) == os.path.abspath(STATIC) else self.send_error(403)
        if p == "/api/sam/status":
            return self.send_json({"ready": os.path.isfile(SM.SAM_WEIGHTS), "model": "sam2.1_t.pt"})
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
            if p == "/api/sam/preview":
                sid = body.get("id")
                if sid not in SESS:
                    return self.send_json({"error": "분석 결과가 만료됐어요. 사진을 다시 올려 주세요."}, 410)
                return self.send_json(preview_sam(sid, body.get("boxes")))
            if p == "/api/sam/commit":
                sid = body.get("id")
                if sid not in SESS:
                    return self.send_json({"error": "분석 결과가 만료됐어요. 사진을 다시 올려 주세요."}, 410)
                return self.send_json(commit_sam(sid, body.get("preview_id"), body.get("answers")))
            if p == "/api/judge":
                sid = body.get("id")
                if sid not in SESS:
                    return self.send_json({"error": "분석 결과가 만료됐어요. 사진을 다시 올려 주세요."}, 410)
                return self.send_json({"id": sid, "result": run_judge(sid, body.get("answers"))})
            if p == "/api/exclude":
                sid = body.get("id")
                if sid not in SESS:
                    return self.send_json({"error": "분석 결과가 만료됐어요. 사진을 다시 올려 주세요."}, 410)
                return self.send_json(set_excluded(sid, body.get("idx"), body.get("excluded", True),
                                                   body.get("answers"), reset=body.get("reset") is True))
            self.send_error(404)
        except SM.SamNotReady as e:
            self.send_json({"error": str(e)}, 503)
        except KeyError as e:
            self.send_json({"error": str(e)}, 410)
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
