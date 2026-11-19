# -*- coding: utf-8 -*-
"""손상 크기 구간별 mask AP 로 후보를 판정한다 (문제 A, 피드백 이후 기준).

주 지표   AP <64² · AP 64²~128²   (val, 신뢰도 필터 없이 전 예측, COCO 방식)
보조      AP 전체 · AP >=128²     (큰 손상이 나빠지지 않는지)

개선 판정 = 다음을 모두 만족
    1. 후보 - 기준 > 학습 노이즈 |기준 - 노이즈용|   (시드만 다른 모델과의 차이)
    2. 후보 - 기준 > 짝지은 부트스트랩 2σ            (같은 사진 표본에서 다시 뽑아 잼)
악화 판정 = 후보 - 기준 < -(두 값 중 큰 것)

사용
    python src/experiments/judge_size.py <split> <기준 캐시> <노이즈용 캐시> <후보 캐시> [<후보 캐시> ...]
    예) python src/experiments/judge_size.py val cache_val_640_cardd_v8s_640_s42 cache_val_640_cardd_v8s_640_s7 cache_val_640_cardd_v8s_640_s42_cl
"""
import json, os, sys, contextlib, io
import numpy as np
from pycocotools.cocoeval import COCOeval
import evalkit as ek

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import *  # noqa: F401,F403

AREAS = [("전체", 0, 1e10), ("<128²", 0, 128 ** 2), ("<64²", 0, 64 ** 2), ("64²~128²", 64 ** 2, 128 ** 2), (">=128²", 128 ** 2, 1e10)]
MAIN = {"<64²", "64²~128²"}
N_BOOT = 200


class AreaEval:
    def __init__(self, gt, cache_name):
        cache = json.load(open(os.path.join(CACHE, cache_name + ".json")))
        _, res = ek.run_pipeline(cache, gt, tau=0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            E = COCOeval(gt.coco, gt.coco.loadRes(res), "segm")
            E.params.areaRng = [[lo, hi] for _, lo, hi in AREAS]
            E.params.areaRngLbl = [a[0] for a in AREAS]
            E.evaluate()
        self.E = E
        self.ids = list(E.params.imgIds)

    def ap(self, ids=None):
        """구간별 AP. ids 가 주어지면 그 사진들만(중복 허용)으로 집계 (evalkit.MapEval.mAP 와 같은 방식)."""
        E = self.E
        if ids is not None:
            pe = E._paramsEval
            pos = {iid: n for n, iid in enumerate(pe.imgIds)}
            sel = [pos[i] for i in ids]
            K0, A0, I0 = len(pe.catIds), len(pe.areaRng), len(pe.imgIds)
            saved = (E.evalImgs, list(pe.imgIds), list(E.params.imgIds))
            new = []
            for k in range(K0):
                for a in range(A0):
                    base = k * A0 * I0 + a * I0
                    new.extend(saved[0][base + i] for i in sel)
            fake = list(range(len(sel)))
            E.evalImgs = new; pe.imgIds = fake; E.params.imgIds = fake
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                E.accumulate()
            prec = E.eval["precision"]
            out = []
            for a in range(len(AREAS)):
                p = prec[:, :, :, a, -1]; p = p[p > -1]
                out.append(float(p.mean() * 100) if p.size else float("nan"))
            return np.array(out)
        finally:
            if ids is not None:
                E.evalImgs, pe.imgIds, E.params.imgIds = saved[0], saved[1], saved[2]


def main():
    split, base_n, noise_n, cands = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    gt = ek.GT(split)
    base, noise = AreaEval(gt, base_n), AreaEval(gt, noise_n)
    b0, n0 = base.ap(), noise.ap()
    tn = np.abs(b0 - n0)
    rng = np.random.default_rng(0)
    ids = np.array(base.ids)
    boots = [rng.choice(ids, size=len(ids), replace=True) for _ in range(N_BOOT)]
    base_b = np.array([base.ap(s) for s in boots])
    L = ["%s · 기준 %s · 노이즈용 %s · 신뢰도 필터 없음 · 부트스트랩 %d회" % (split, base_n, noise_n, N_BOOT), ""]
    summary = {}
    for cn in cands:
        cand = AreaEval(gt, cn)
        c0 = cand.ap()
        diff_b = np.array([cand.ap(s) for s in boots]) - base_b
        two_sig = 2 * diff_b.std(axis=0)            # 구간마다 따로
        L.append("후보 %s" % cn)
        L.append("%-10s %8s %8s %8s %9s %9s %8s  판정" % ("구간", "기준", "노이즈용", "후보", "후보-기준", "학습노이즈", "부트2σ"))
        rows = {}
        for i, (lbl, _, _) in enumerate(AREAS):
            d = c0[i] - b0[i]; thr = max(tn[i], two_sig[i])
            v = "개선" if d > thr else ("악화" if d < -thr else "노이즈 이내")
            L.append("%-10s %8.1f %8.1f %8.1f %+9.1f %9.1f %8.1f  %s%s" % (
                lbl, b0[i], n0[i], c0[i], d, tn[i], two_sig[i], v, "   (주 지표)" if lbl in MAIN else ""))
            rows[lbl] = dict(base=b0[i], noise=n0[i], cand=c0[i], diff=d, train_noise=tn[i], boot2s=two_sig[i], verdict=v)
        main_ok = all(rows[m]["verdict"] == "개선" for m in MAIN)
        any_main = any(rows[m]["verdict"] == "개선" for m in MAIN)
        big_ok = rows[">=128²"]["verdict"] != "악화"
        L.append("=> %s" % ("채택 후보 (주 지표 모두 개선, 큰 손상 유지)" if main_ok and big_ok else
                            "부분 개선 (주 지표 일부만 개선)" if any_main and big_ok else
                            "큰 손상 악화" if not big_ok else "개선 없음"))
        L.append("")
        summary[cn] = rows
    txt = "\n".join(L); print(txt)
    tag = "%s__%s" % (base_n, "__".join(cands))[:180]
    open(os.path.join(RESULTS_EXP, "judge_size_%s.txt" % tag), "w", encoding="utf-8").write(txt)
    json.dump(summary, open(os.path.join(RESULTS_EXP, "judge_size_%s.json" % tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
