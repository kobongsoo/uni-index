#----------------------------------------------------------------------
# SC-005 — 말 없는 · 깨진 음성 · 동영상을 섞어 색인해도 멈추지 않는지, 말 없는 파일에서 글을 지어내는지
# - 실행 : ../.venv/bin/python robust.py
#----------------------------------------------------------------------
import os
import shutil

from measure import HERE, open_index

DATASET = "/Volumes/데이터/project/dataset/음성/e2e"


def main():
    folder = f'{HERE}/data/robust'
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    for kind in ["no_speech", "formats"]:
        for name in sorted(os.listdir(f'{DATASET}/{kind}')):
            if os.path.isfile(f'{DATASET}/{kind}/{name}') and not name.startswith("."):
                shutil.copyfile(f'{DATASET}/{kind}/{name}', f'{folder}/{kind}__{name}')
    # 깨진 것 : 앞부분만 · 가운데가 망가짐 · 가짜 · 빈 것 · 재생 목록으로 속인 것
    for source, label in [("vid_000.mp4", "동영상"), ("aud_000.mp3", "음성")]:
        with open(f'{HERE}/data/docs/{source}', "rb") as f:
            data = f.read()
        extension = os.path.splitext(source)[1]
        middle = len(data) // 2
        for name, body in [("앞30%", data[:len(data) * 3 // 10]), ("가운데망가짐", data[:middle] + os.urandom(20000) + data[middle + 20000:]),
                           ("가짜", os.urandom(50000)), ("빈것", b""), ("목록", b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n")]:
            with open(f'{folder}/broken__{label}_{name}{extension}', "wb") as f:
                f.write(body)
    index = open_index("robust", False)
    lines:list = []
    report = index.call("index", {"path": folder, "groups": ["all"]}, on_progress=lines.append)
    print({key: report[key] for key in ["total", "added", "chunks", "images", "stopped", "elapsed_sec"]}, "실패", len(report["failed"]))
    for failure in report["failed"]:
        print("  실패:", os.path.basename(failure["path"]), "|", failure["reason"][:110])
    for document in index.call("list_documents")["documents"]:
        if document["title"].startswith(("no_speech", "broken")):
            text = str(index.call("get_document", {"doc_id": document["doc_id"], "groups": ["all"]}))
            print("  ", document["title"], "|", text.replace("\n", " ")[:330])
    index.close()


if __name__ == "__main__":
    main()
