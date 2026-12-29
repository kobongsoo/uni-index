#----------------------------------------------------------------------
# 시험용 가짜 매체 처리기 => 파일 첫 줄의 지시대로 움직인다 (표준 라이브러리만 씀)
# - 'ok 글자'    : 파일 내용을 그대로 '그림'으로 주고, 글자를 도면 글자로 줌      - 'two' : 그림 두 장
# - 'die'        : 도중에 죽음     - 'sleep' : 손자 프로세스까지 띄우고 멈춤     - 'escape' : 폴더 밖 이름을 줌
# - .mp3 · .mp4 : '말 한 줄' 이 소리 조각 하나(10초 간격). '---' 뒤는 장면 그림들 (장면마다 20초)
#----------------------------------------------------------------------
import json
import os
import signal
import subprocess
import sys
import time

if "--version" in sys.argv:
    print(os.environ.get("FAKE_WORKER_VERSION", "1"))
    sys.exit(0)
path = sys.argv[sys.argv.index("--input") + 1]
out_dir = sys.argv[sys.argv.index("--out-dir") + 1]
with open(os.environ["FAKE_WORKER_LOG"], "a", encoding="utf-8") as f:
    f.write(out_dir + "\n")
if path.lower().endswith(".pdf"):                       # PDF 는 이름의 지시대로. pdfium 의 진짜 경로를 받아야 함
    assert os.path.isfile(sys.argv[sys.argv.index("--pdfium") + 1])
    content = os.path.splitext(os.path.basename(path))[0].replace("_", " ")
else:
    assert "--pdfium" not in sys.argv
    with open(path, encoding="utf-8") as f:
        content = f.read()
order = content.split()[0]
if order == "fail":
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"error": "내용이 없는 PDF"}, f)
    sys.exit(0)
if order == "die":
    print("처리기 안에서 난 오류", file=sys.stderr)
    sys.stderr.flush()
    if hasattr(signal, "SIGKILL"):
        os.kill(os.getpid(), signal.SIGKILL)
    os._exit(9)
if order == "sleep":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with open(os.environ["FAKE_WORKER_LOG"] + ".pid", "w", encoding="utf-8") as f:
        f.write(str(child.pid))
    time.sleep(60)
if path.endswith((".mp3", ".mp4")):
    speech, *scenes = content.split("---")
    audio:list = []
    for number, line in enumerate([line for line in speech.split("\n") if line.strip() != ""]):
        with open(os.path.join(out_dir, f'a{number}.wav'), "w", encoding="utf-8") as f:
            f.write(line)
        audio.append({"file": f'a{number}.wav', "start_ms": number * 10000})
    images:list = []
    for number, scene in enumerate(scenes):
        for name in [f's{number}.png', f's{number}.jpg']:
            with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
                f.write(scene)
        images.append({"file": f's{number}.png', "preview": f's{number}.jpg', "label": "", "start_ms": number * 20000, "end_ms": (number + 1) * 20000})
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"kind": "video" if path.endswith(".mp4") else "audio", "format": path[-3:], "duration_ms": 60000, "audio": audio, "images": images,
                   "warnings": [], "error": ""}, f)
    sys.exit(0)
pictures = content.split("---") if order == "two" else [content]
images:list = []
for number, picture in enumerate(pictures, start=1):
    for name in [f'{number}.png', f'{number}.jpg']:
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            f.write(picture)
    images.append({"file": f'{number}.png', "preview": f'{number}.jpg', "label": "Model", "page": number})
if order == "escape":
    images[0]["file"] = "../밖.png"
is_model = path.lower().endswith((".step", ".stp", ".stl"))
result = {"kind": "cad3d" if is_model else "cad" if path.endswith(".dxf") else "image", "format": os.path.splitext(path)[1][1:],
          "texts": [content] if path.endswith(".dxf") or is_model else [], "images": images, "warnings": [], "error": ""}
with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
    json.dump(result, f)
