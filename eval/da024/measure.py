#----------------------------------------------------------------------
# DA-024 3단계 판정 — 완성된 라이브러리(search_by_file)로 비슷한 동영상 · 녹음 찾기 (SC-004 · SC-005)
# - 준비 : prep.py → build.py docs, 서버 8091 · 8092, source ../servers.env
# - 실행 : ../.venv/bin/python measure.py [judge|tune]
# - 출력 : runs/<이름>.json · 화면의 표
# - 자리 오차 = 첫 자리(spans[0])의 시작이 실제 시작과 얼마나 다른지. 정답이 두 문서면 앞 3개에 든 것마다 잼
#----------------------------------------------------------------------
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f'{HERE}/../stage3', f'{HERE}/../stage2', f'{HERE}/../../bindings/python']
from build import ROOT, AV, OPTIONS                  # noqa: E402
from uni_index import UniIndex                       # noqa: E402

LIB = os.environ.get("UNI_TEST_LIB", f'{ROOT}/rust/target/release/libuni_index.dylib')


# 비율의 95% 구간 (윌슨) => 모두 맞아도 구간이 0이 되지 않게
def rate(values:list)->str:
    n, p, z = len(values), float(np.mean(values)), 1.96
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f'{p:.3f} [{max(middle - half, 0):.3f}, {min(middle + half, 1):.3f}] ({sum(values)}/{n})'


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "judge"
    with open(f'{HERE}/data/truth.json', encoding="utf-8") as f:
        questions = [row for row in json.load(f) if row["split"] == split]
    with UniIndex(LIB, options={**OPTIONS, "db": f'{HERE}/data/docs.db', "media": {**OPTIONS["media"], "av": AV}}) as index:
        for question in questions:
            start_time = time.monotonic()
            answer = index.call("search_by_file", {"path": f'{HERE}/data/questions/{question["file"]}', "groups": ["all"], "top_k": 5})
            question["elapsed"] = time.monotonic() - start_time
            question["answer"] = answer
            assert answer["status"] == "ok", answer
    with open(f'{HERE}/runs/{split}.json', "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=1)

    def show(label:str, key:str, groups:list):
        rows = [row for row in questions if row["group"] in groups]
        asked = [row for row in rows if row["answer"]["question"]["scenes" if key == "scene_hits" else "speech"] > 0]
        first:list = []; top3:list = []; places:list = []
        for row in asked:
            hits = row["answer"][key]
            first.append(hits[0]["title"] in row["truth"])
            top3.append(any(hit["title"] in row["truth"] for hit in hits[:3]))
            for hit in hits[:3]:
                start = row["truth"].get(hit["title"])
                if start is not None:
                    span = hit["spans"][0]
                    places.append(abs(span["start_ms"] - (start + span["asked_start_ms"])) <= 10000)
        print(f'{label:22} 앞1 {rate(first)}  앞3 {rate(top3)}' + (f'  자리 {rate(places)}' if places else "") + f'  견줄 것 없음 {len(rows) - len(asked)}')
    print(f'== {split}')
    for name, groups in [("동영상 일부", ["동영상 일부"]), ("긴 동영상 구간", ["긴 동영상 구간"]), ("동영상 모두", ["동영상 일부", "긴 동영상 구간"])]:
        show(f'장면 · {name}', "scene_hits", groups)
        show(f'말   · {name}', "speech_hits", groups)
    show("말   · 녹음 일부", "speech_hits", ["녹음 일부"])
    show("말   · 같은 주제", "speech_hits", ["같은 주제"])
    seconds = np.array([row["elapsed"] for row in questions])
    print(f'*건당 초:중앙 {np.median(seconds):.2f} · p90 {np.percentile(seconds, 90):.2f} · 합계 {seconds.sum():.0f}')


if __name__ == "__main__":
    main()
