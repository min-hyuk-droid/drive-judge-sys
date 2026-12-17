# -*- coding: utf-8 -*-
"""공식 배포본(zip)과 공식 저장소(GitHub)에 학습 가중치가 있는지 전수 확인."""
import os, sys, collections, json, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import EXTERNAL  # noqa: E402
import cardd_zip  # noqa: E402

names = [e["name"] for e in cardd_zip.central_directory()]

# 저자 GitHub 저장소 파일 목록 (없으면 GitHub API 로 받아 data/external 에 둔다)
TREE = os.path.join(EXTERNAL, "cardd_repo_tree.json")
if not os.path.exists(TREE):
    url = "https://api.github.com/repos/CarDD-USTC/CarDD-USTC.github.io/git/trees/main?recursive=1"
    with urllib.request.urlopen(url, timeout=60) as r, open(TREE, "wb") as f:
        f.write(r.read())

print("=" * 66)
print("1) 공식 배포본 zip — 확장자 전수")
print("=" * 66)
ext = collections.Counter()
for n in names:
    if n.endswith("/"):
        ext["(폴더)"] += 1
    else:
        ext[os.path.splitext(n)[1].lower() or "(확장자없음)"] += 1
for k, v in ext.most_common():
    print("   %-16s %6d" % (k, v))

W = [".pt", ".pth", ".ckpt", ".weights", ".onnx", ".pkl", ".h5", ".safetensors", ".tar"]
hit = [n for n in names if any(n.lower().endswith(w) for w in W)]
print()
print("   가중치로 보이는 파일: %d개" % len(hit))
for n in hit[:10]:
    print("     ", n)

print()
print("=" * 66)
print("2) 공식 GitHub 저장소 — 확장자 전수")
print("=" * 66)
t = json.load(open(TREE, encoding="utf-8"))["tree"]
blobs = [e["path"] for e in t if e["type"] == "blob"]
ext2 = collections.Counter(os.path.splitext(b)[1].lower() or "(없음)" for b in blobs)
for k, v in ext2.most_common(12):
    print("   %-16s %6d" % (k, v))
hit2 = [e for e in t if e["type"] == "blob"
        and any(e["path"].lower().endswith(w) for w in W)]
print()
print("   가중치로 보이는 파일: %d개" % len(hit2))
for e in hit2:
    print("      %-62s %s bytes" % (e["path"], e.get("size")))
print()
print("=" * 66)
print("확인한 채널: 공식 zip 전수 · 공식 GitHub 전수 · 프로젝트 페이지 링크 3개")
print("저자에게 직접 요청하는 경로는 확인하지 않았음")
