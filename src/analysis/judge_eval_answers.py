# -*- coding: utf-8 -*-
"""판정 모듈 200장 — '운전자가 질문에 정직하게 답한 경우' 조건 (규칙은 그대로, 답만 넣음)
운전자 답은 2차 정답 판정 때 체크한 근거에서 만듦 (사진을 본 사람이 답했다고 가정):
  size  ← 찌그러짐 작음/중간/매우 큼 체크 (여러 개면 가장 큰 것, 없으면 모름)
  loose ← 떨어짐·덜렁거림(이격) 체크 / lamp_damage ← 램프 손상 체크 / paint ← 도장 벗겨짐 체크
  light · door · noise 는 사진으로 알 수 없어 모름(None)
주의: 정답 쪽 정보로 답을 만들었으므로 '질문 흐름이 잘 될 때의 상한' 이지 실제 사용 성능이 아님.
사용  python -I src/analysis/judge_eval_answers.py <2차 정답 csv>   → data/cache/judge_pred_200_answers.json
"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "decision"))
from paths import DATA, CACHE  # noqa: E402
import judge  # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
G = os.path.join(DATA, "judge_gt")
gt = {r["id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))}
out = {}
for i, r in sorted(gt.items()):
    t = r["tags"].split("|")
    size = "large" if any("매우 큼" in x for x in t) else "medium" if any("찌그러짐 중간" in x for x in t) else \
           "small" if any("찌그러짐 작음" in x for x in t) else None
    ans = {"size": size, "loose": any("이격" in x for x in t) or None, "lamp_damage": any("램프 손상" in x for x in t) or None,
           "paint": any("도장 벗겨짐" in x for x in t) or None}
    _, _, res = judge.run(os.path.join(G, "images", i + ".jpg"), answers=ans, card=False)
    out[i] = {"level": res["level"], "reasons": res.get("reasons"), "answers": ans}
json.dump({"meta": {"조건": "운전자 답 넣음 (정답 체크에서 만든 답, 상한)"}, "pred": out},
          open(os.path.join(CACHE, "judge_pred_200_answers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장", len(out))
