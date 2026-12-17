# -*- coding: utf-8 -*-
"""덴트 깊이 라벨링 도구 — 로컬 웹 페이지 (브라우저에서 키보드로 라벨)

왜   등급의 깊이 축: 덴트가 '도장 멀쩡 / 도장 손상 / 꺾임·찢어짐' 중 어디인가.
     CarDD 에는 이 라벨이 없다 (docs/analysis/등급체계_크기깊이_사전등록.txt).
누가 혼자(--part 전체, 기본) 또는 두 사람(--part A / B)이 따로 라벨한다.
순서 1) 공통 200개 → 2) val · test 나머지 (분류기 평가용) → 3) train (분류기 학습용)
     중간에 멈춰도 앞쪽부터 쓸모가 있도록 이 순서로 나온다.
노이즈 혼자일 때: 하루 이상 지난 뒤 --retest 로 공통 200개를 다른 순서로 다시 라벨 (이전 라벨은 안 보임)
     → python src/label/agreement.py <이름> <이름>_재검  (같은 사람이 시간을 두고 얼마나 똑같이 고르는가)
     두 사람일 때: 공통 200개를 각자 라벨 → agreement.py <이름1> <이름2>

사용  python src/label/dent_depth_tool.py --name <이름>                (혼자, 전체 2,543개)
      python src/label/dent_depth_tool.py --name <이름> --retest       (재검 200개)
      python src/label/dent_depth_tool.py --name <이름> --part A       (둘이 나눌 때)
      → 브라우저에서 http://127.0.0.1:8765 (자동으로 열림)
키    3 찢어짐·구멍·벌어짐(Q1) · 2 다른 층 드러남(Q2) · 1 둘 다 아니오 · 0 답할 수 없음 · ← / Backspace 이전 · → 건너뛰기 · H 윤곽선 숨기기
저장  data/labels/dent_depth_<이름>.json (라벨할 때마다 바로 저장, 다시 켜면 이어서). CarDD 사진은 이 컴퓨터 밖으로 나가지 않는다.
"""
import os, sys, json, random, argparse, threading, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import *  # noqa: F401,F403,E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--part", choices=["A", "B", "전체"], default="전체")
ap.add_argument("--retest", action="store_true", help="공통 200개를 다른 순서로 다시 라벨 (혼자일 때 노이즈 측정)")
ap.add_argument("--recheck", action="store_true", help="공통 200개 중 50개만 다시 라벨 (기준을 잘못 이해했을 때 재확인)")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--no-open", action="store_true", help="브라우저 자동으로 열지 않기")
args = ap.parse_args()

LABELS = {"1": "도장 멀쩡", "2": "다른 층 드러남", "3": "찢어짐·구멍·벌어짐", "0": "답할 수 없음"}
# 판단 순서 (2026-10-29 개정 — "정도" 대신 보이는 사실): Q1 찢어짐·구멍·깨짐·벌어짐 → 3, Q2 다른 색 층 노출 → 2, 아니면 1
N_COMMON = 200
LDIR = os.path.join(DATA, "labels"); os.makedirs(LDIR, exist_ok=True)
ITEMS_P = os.path.join(LDIR, "dent_items.json")
OUT_P = os.path.join(LDIR, "dent_depth_%s%s.json" % (args.name, "_재검" if args.retest else "_재확인" if args.recheck else ""))
SHOWN = {77, 112, 55, 36, 72, 90, 60, 74, 0, 3, 118, 177}   # 불일치 사례로 Claude 라벨을 이미 보여 준 12개 — 재확인에서 뺌


def build_items():
    """모든 덴트 정답을 고정 순서로. 두 사람이 같은 파일을 쓰도록 한 번 만들고 저장한다."""
    per = {}
    for s in ("val", "test", "train"):
        d = json.load(open(os.path.join(ANN, "instances_%s2017.json" % s), encoding="utf-8"))
        imgs = {i["id"]: i for i in d["images"]}
        per[s] = [{"key": "%s/%d" % (s, a["id"]), "split": s, "file": imgs[a["image_id"]]["file_name"],
                   "W": imgs[a["image_id"]]["width"], "H": imgs[a["image_id"]]["height"],
                   "bbox": a["bbox"], "seg": a["segmentation"]}
                  for a in d["annotations"] if a["category_id"] == 1]
    rng = random.Random(0)
    vt = per["val"] + per["test"]; rng.shuffle(vt); rng.shuffle(per["train"])
    items = []
    for i, it in enumerate(vt[:N_COMMON]):
        items.append(dict(it, who="공통"))
    for i, it in enumerate(vt[N_COMMON:]):
        items.append(dict(it, who="A" if i % 2 == 0 else "B"))
    for i, it in enumerate(per["train"]):
        items.append(dict(it, who="A" if i % 2 == 0 else "B"))
    json.dump(items, open(ITEMS_P, "w", encoding="utf-8"), ensure_ascii=False)
    return items


ITEMS = json.load(open(ITEMS_P, encoding="utf-8")) if os.path.exists(ITEMS_P) else build_items()
if args.recheck:    # 10/29: 처음에 질문형 기준 대신 '찌그러진 정도' 로 라벨함 → 기준대로 50개만 다시
    QUEUE = [i for i, it in enumerate(ITEMS) if it["who"] == "공통" and i not in SHOWN]
    random.Random(7).shuffle(QUEUE); QUEUE = QUEUE[:50]
elif args.retest:   # 공통 200개를 처음과 다른 순서로 (순서 기억으로 맞히지 않도록)
    QUEUE = [i for i, it in enumerate(ITEMS) if it["who"] == "공통"]; random.Random(99).shuffle(QUEUE)
else:
    QUEUE = [i for i, it in enumerate(ITEMS) if args.part == "전체" or it["who"] in ("공통", args.part)]
labels = json.load(open(OUT_P, encoding="utf-8")) if os.path.exists(OUT_P) else {}
lock = threading.Lock()


def save():
    tmp = OUT_P + ".tmp"
    json.dump(labels, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    os.replace(tmp, OUT_P)


def mask_of(it):
    m = np.zeros((it["H"], it["W"]), np.uint8)
    seg = it["seg"]
    if isinstance(seg, list):
        for p in seg:
            cv2.fillPoly(m, [np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
    else:
        from pycocotools import mask as mu
        rle = mu.frPyObjects(seg, it["H"], it["W"]) if isinstance(seg.get("counts"), list) else seg
        m = mu.decode(rle).astype(np.uint8)
    return m


def render(i, kind, outline):
    it = ITEMS[i]
    img = cv2.imdecode(np.fromfile(os.path.join(IMAGES[it["split"]], it["file"]), np.uint8), cv2.IMREAD_COLOR)
    x, y, w, h = [int(round(v)) for v in it["bbox"]]
    if kind == "ctx":     # 전체 사진 + 위치 상자
        v = img.copy(); cv2.rectangle(v, (x, y), (x + w, y + h), (0, 255, 255), 3)
        s = 520 / max(v.shape[:2])
    else:                 # 손상 확대 (둘레 40% 여유)
        mg = int(0.4 * max(w, h)) + 20
        x0, y0 = max(0, x - mg), max(0, y - mg); x1, y1 = min(img.shape[1], x + w + mg), min(img.shape[0], y + h + mg)
        v = img.copy()
        if outline:
            cs, _ = cv2.findContours(mask_of(it), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(v, cs, -1, (0, 0, 255), 2)
        v = v[y0:y1, x0:x1]
        s = min(4.0, 760 / max(v.shape[:2]))
    v = cv2.resize(v, (int(v.shape[1] * s), int(v.shape[0] * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>덴트 깊이 라벨링</title>
<style>
body{margin:0;font-family:'Malgun Gothic',sans-serif;background:#1e1f22;color:#e6e6e6}
.top{display:flex;gap:16px;align-items:center;padding:10px 16px;background:#2b2d31}
.bar{flex:1;height:8px;background:#444;border-radius:4px;overflow:hidden}.bar>div{height:100%;background:#4caf50}
.main{display:flex;gap:16px;padding:12px 16px;align-items:flex-start}
.imgs{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}
img{border-radius:6px;background:#000}
.side{width:340px;min-width:300px;font-size:14px;line-height:1.55}
.btn{display:block;width:100%;margin:6px 0;padding:10px;border:0;border-radius:6px;font-size:15px;text-align:left;cursor:pointer;background:#3a3c42;color:#eee}
.btn.on{outline:3px solid #ffd54f}
.k{display:inline-block;width:22px;font-weight:bold;color:#ffd54f}
.guide{background:#2b2d31;border-radius:6px;padding:10px 12px;margin-top:12px}
.guide b{color:#ffd54f}.tag{padding:2px 8px;border-radius:4px;background:#555;font-size:12px}
</style></head><body>
<div class="top"><b>덴트 깊이 라벨링</b><span id="who"></span><div class="bar"><div id="prog"></div></div><span id="cnt"></span></div>
<div class="main">
 <div class="imgs"><img id="crop"><img id="ctx"></div>
 <div class="side">
  <div><span id="pos"></span> <span class="tag" id="grp"></span> <span class="tag" id="cur"></span></div>
  <div class="guide" style="margin-top:0">
   <b>Q1</b> 빨간 선 안에 <b>찢어짐 · 구멍 · 깨진 조각 · 틈이 벌어짐</b>(부품이 제자리에서 떨어짐)이 보이나? → 예면 <b>3</b><br>
   <b>Q2</b> 빨간 선 안에 <b>원래 차 색과 다른 층</b>(흰색·회색 하도, 은색 금속, 검은 플라스틱 소재, 녹)이 드러난 곳이 보이나? → 예면 <b>2</b><br>
   둘 다 아니오 → <b>1</b> · 흐리거나 가려져 Q1·Q2 에 답할 수 없음 → <b>0</b><br>
   <span style="color:#ff8a80;font-weight:bold">· 찌그러진 정도는 보지 않는다 — 아무리 심하게 구겨져도 Q1 · Q2 로만 정한다</span><br><span style="color:#aaa">
   · 상대 차 도료 · 고무 자국처럼 <u>표면에 묻은 것</u>은 다른 층이 아니다. 묻은 건지 벗겨진 건지 헷갈리면 0<br>
   · H 로 빨간 선을 숨기면 경계 부분이 잘 보인다</span>
  </div>
  <button class="btn" data-l="3"><span class="k">3</span>Q1 예 — 찢어짐 · 구멍 · 벌어짐</button>
  <button class="btn" data-l="2"><span class="k">2</span>Q2 예 — 다른 층 드러남</button>
  <button class="btn" data-l="1"><span class="k">1</span>둘 다 아니오 — 도장 멀쩡</button>
  <button class="btn" data-l="0"><span class="k">0</span>답할 수 없음</button>
  <div style="font-size:12px;color:#aaa">← / Backspace 이전 · → 건너뛰기 · H 윤곽선 숨기기/보이기</div>
  </div>
 </div>
</div>
<script>
let S=null, k=0, outline=1;
async function load(){S=await (await fetch('/state')).json(); S.qkeys=new Set(S.queue.map(i=>S.items[i].key));
 document.getElementById('who').textContent=S.name+(S.retest?' · 재검 (이전 라벨 안 보임)':' · 몫 '+S.part); k=S.queue.findIndex(i=>!(S.items[i].key in S.labels)); if(k<0)k=S.queue.length-1; show();}
function show(){const i=S.queue[k], it=S.items[i];
 document.getElementById('crop').src='/img?kind=crop&i='+i+'&o='+outline;
 document.getElementById('ctx').src='/img?kind=ctx&i='+i;
 const n=Object.keys(S.labels).filter(x=>S.qkeys.has(x)).length;
 document.getElementById('cnt').textContent=n+' / '+S.queue.length;
 document.getElementById('prog').style.width=(n/S.queue.length*100)+'%';
 document.getElementById('pos').textContent=(k+1)+'번째';
 document.getElementById('grp').textContent=it.who=='공통'?'공통 200 (노이즈 측정용)':it.split;
 const l=S.labels[it.key]; document.getElementById('cur').textContent=l!==undefined?('현재: '+S.names[l]):'미라벨';
 document.querySelectorAll('.btn').forEach(b=>b.classList.toggle('on',b.dataset.l===l));
 if(k+1<S.queue.length){const j=S.queue[k+1]; new Image().src='/img?kind=crop&i='+j+'&o='+outline; new Image().src='/img?kind=ctx&i='+j;}}  // 다음 사진 미리 받기
async function put(l){const it=S.items[S.queue[k]];
 await fetch('/label',{method:'POST',body:JSON.stringify({key:it.key,label:l})}); S.labels[it.key]=l;
 if(k<S.queue.length-1)k++; show();}
document.querySelectorAll('.btn').forEach(b=>b.onclick=()=>put(b.dataset.l));
document.onkeydown=e=>{if(!S)return;
 if('1230'.includes(e.key)&&e.key.length==1)put(e.key);
 else if(e.key=='ArrowLeft'||e.key=='Backspace'){e.preventDefault();if(k>0)k--;show();}
 else if(e.key=='ArrowRight'){if(k<S.queue.length-1)k++;show();}
 else if(e.key=='h'||e.key=='H'){outline=1-outline;show();}};
load();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype, code=200):
        self.send_response(code); self.send_header("Content-Type", ctype)
        # 사진은 같은 주소면 내용이 같으니 캐시 허용 (다음 사진 미리 받기가 먹도록), 상태 · 라벨은 캐시 금지
        self.send_header("Cache-Control", "private, max-age=3600" if ctype == "image/jpeg" and code == 200 else "no-store")
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/":
            self.send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif u.path == "/state":
            st = {"name": args.name, "part": args.part, "retest": args.retest, "names": LABELS, "queue": QUEUE, "labels": labels,
                  "items": [{"key": it["key"], "split": it["split"], "who": it["who"]} for it in ITEMS]}
            self.send(json.dumps(st, ensure_ascii=False).encode("utf-8"), "application/json")
        elif u.path == "/img":
            try:
                self.send(render(int(q["i"][0]), q["kind"][0], q.get("o", ["1"])[0] == "1"), "image/jpeg")
            except Exception as e:  # 사진이 없거나 경로가 다르면 알려 준다
                self.send(str(e).encode("utf-8"), "text/plain; charset=utf-8", 500)
        else:
            self.send(b"", "text/plain", 404)

    def do_POST(self):
        if self.path != "/label":
            return self.send(b"", "text/plain", 404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if d["label"] not in LABELS:
            return self.send(b"bad label", "text/plain", 400)
        with lock:
            labels[d["key"]] = d["label"]; save()
        self.send(b"ok", "text/plain")


if __name__ == "__main__":
    print("라벨러 %s · 몫 %s · 맡은 개수 %d (공통 %d 포함) · 이미 라벨 %d" %
          (args.name, args.part, len(QUEUE), N_COMMON, sum(ITEMS[i]["key"] in labels for i in QUEUE)))
    print("저장 위치:", OUT_P)
    url = "http://127.0.0.1:%d" % args.port
    print("브라우저:", url, " (끝내려면 Ctrl+C — 라벨은 이미 저장돼 있음)")
    if not args.no_open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
