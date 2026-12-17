# -*- coding: utf-8 -*-
"""AI Hub 전체 데이터 확인 (본 학습 사전등록 0절) — 압축을 풀지 않고 zip 안을 바로 읽는다.

확인  파일 수 · 라벨 항목 · 손상 종류 · 부품 · 심각도 · 수리 값이 채워졌는지 · 사진 짝 · 샘플 1,200장과 겹침
사용  python src/data/inspect_aihub_full.py <'160. 차량파손 이미지 데이터' 폴더>
출력  results/aihub581_full_inspect.json · 화면 요약
"""
import collections as C
import json, os, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import EXTERNAL, RESULTS  # noqa: E402

ROOT = os.path.join(sys.argv[1], "01.데이터")
TR, VA = os.path.join(ROOT, "1.Training"), os.path.join(ROOT, "2.Validation")
Z = {"TL_damage": (TR, "2.라벨링데이터"), "TL_damage_part": (TR, "2.라벨링데이터"),
     "VL_damage": (VA, "2.라벨링데이터"), "VL_damage_part": (VA, "2.라벨링데이터"),
     "TS_damage": (TR, "1.원천데이터"), "TS_damage_part": (TR, "1.원천데이터"),
     "VS_damage": (VA, "1.원천데이터"), "VS_damage_part": (VA, "1.원천데이터")}
PAIR = {"TL_damage": "TS_damage", "TL_damage_part": "TS_damage_part",
        "VL_damage": "VS_damage", "VL_damage_part": "VS_damage_part"}
SAMPLE = os.path.join(EXTERNAL, "aihub581_sample", "라벨링데이터", "TL_damage", "damage")


def open_zip(name):
    return zipfile.ZipFile(os.path.join(Z[name][0], Z[name][1], name + ".zip"), metadata_encoding="cp949")


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def summarize(name):
    s = dict(json=0, 깨진파일=0, 출처=C.Counter(), 항목=C.Counter(), 사진크기=C.Counter(), 손상수=C.Counter(), 손상사진=C.Counter(),
             부품=C.Counter(), 심각도=C.Counter(), 수리있음=0, 라벨없는사진=0, 첫폴더=C.Counter(), 부품항목값=C.Counter())
    example = None
    names = set()
    with open_zip(name) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            s["첫폴더"][info.filename.split("/")[0]] += 1
            s["json"] += 1
            names.add(stem(info.filename))
            try:
                d = json.loads(z.read(info).decode("utf-8-sig"))
            except Exception:
                s["깨진파일"] += 1
                continue
            if example is None:
                example = {k: (v if k != "annotations" else v[:1]) for k, v in d.items()}
            s["출처"][d.get("info", {}).get("name")] += 1
            im = d.get("images", {})
            s["사진크기"][(im.get("width"), im.get("height"))] += 1
            anns = d.get("annotations", [])
            if not anns:
                s["라벨없는사진"] += 1
            kinds = set()
            has_repair = False
            for a in anns:
                for k in a:
                    s["항목"][k] += 1
                kinds.add(a.get("damage"))
                s["손상수"][a.get("damage")] += 1
                s["부품"][a.get("part")] += 1
                s["심각도"][a.get("level")] += 1
                has_repair |= bool(a.get("repair"))
            s["수리있음"] += has_repair
            for k in kinds:
                s["손상사진"][k] += 1
    return s, names, example


def clean(s):
    out = {}
    for k, v in s.items():
        if isinstance(v, C.Counter):
            out[k] = [[str(a), b] for a, b in v.most_common(40)]
        else:
            out[k] = v
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res, stems = {}, {}
    for name in PAIR:
        s, names, ex = summarize(name)
        res[name] = clean(s); res[name]["예시"] = ex; stems[name] = names
        print("\n== %s  라벨 %d (깨짐 %d, 라벨 없는 사진 %d)" % (name, s["json"], s["깨진파일"], s["라벨없는사진"]))
        print("  첫 폴더", dict(s["첫폴더"]))
        print("  출처", dict(s["출처"]))
        print("  항목", dict(s["항목"]))
        print("  손상 수", s["손상수"].most_common(8))
        print("  손상 사진", s["손상사진"].most_common(8))
        print("  부품", s["부품"].most_common(12))
        print("  심각도", s["심각도"].most_common(8))
        print("  수리 값 있는 사진 %d" % s["수리있음"])
        print("  사진 크기", s["사진크기"].most_common(5))
        print("  예시", json.dumps(ex, ensure_ascii=False)[:700])

    print("\n== 사진 짝")
    for lab, img in PAIR.items():
        with open_zip(img) as z:
            files = [i for i in z.infolist() if not i.is_dir()]
        ims = {stem(i.filename) for i in files}
        ext = C.Counter(os.path.splitext(i.filename)[1].lower() for i in files)
        res[img] = dict(파일=len(files), 확장자=dict(ext))
        print("  %-16s 라벨 %d / 사진 %d, 짝 없는 라벨 %d, 라벨 없는 사진 %d, 확장자 %s"
              % (lab, len(stems[lab]), len(ims), len(stems[lab] - ims), len(ims - stems[lab]), dict(ext)))
        res[lab]["짝"] = dict(사진=len(ims), 짝없는라벨=len(stems[lab] - ims), 라벨없는사진=len(ims - stems[lab]))
        stems[img] = ims

    print("\n== 겹침 (파일 이름 기준)")
    sample = {stem(f) for f in os.listdir(SAMPLE)}
    for a in PAIR:
        print("  샘플 1,200장 ∩ %-15s %d" % (a, len(sample & stems[a])))
        res[a]["샘플겹침"] = len(sample & stems[a])
    print("  TL_damage ∩ TL_damage_part %d" % len(stems["TL_damage"] & stems["TL_damage_part"]))
    print("  TL_damage ∩ VL_damage %d · TL_damage_part ∩ VL_damage_part %d"
          % (len(stems["TL_damage"] & stems["VL_damage"]), len(stems["TL_damage_part"] & stems["VL_damage_part"])))
    json.dump(res, open(os.path.join(RESULTS, "aihub581_full_inspect.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
