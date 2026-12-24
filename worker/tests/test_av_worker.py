#----------------------------------------------------------------------
# 음성 · 동영상 처리기 시험 (소리 · 화면을 ffmpeg 로 만들어 돌림)
# - 실행 : UNI_FFMPEG=/opt/homebrew/bin/ffmpeg python -m pytest worker/tests      (numpy · pillow 필요. ffmpeg 가 없으면 건너뜀)
#----------------------------------------------------------------------
import json
import os
import shutil
import subprocess
import sys
import wave

import pytest

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "uni_av_worker.py")
FFMPEG = os.environ.get("UNI_FFMPEG", "") or shutil.which("ffmpeg") or ""
pytestmark = pytest.mark.skipif(FFMPEG == "", reason="ffmpeg 가 없음")


def make(path, *options):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *options, str(path)], check=True)
    return path


def run(path, tmp_path, ffmpeg:str=FFMPEG)->dict:
    out_dir = tmp_path / "결과"
    out_dir.mkdir()
    result = subprocess.run([sys.executable, WORKER, "--input", str(path), "--out-dir", str(out_dir), "--ffmpeg", ffmpeg], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads((out_dir / "result.json").read_text(encoding="utf-8"))


def test_long_sound_is_cut_at_quiet_place(tmp_path):
    # 60초 가운데 24 ~ 25초만 조용함 => 첫 조각은 거기서 끝남
    path = make(tmp_path / "소리.mp3", "-f", "lavfi", "-i", "sine=frequency=300:duration=60", "-af", "volume=0:enable='between(t,24,25)'")
    result = run(path, tmp_path)
    assert (result["kind"], result["images"], result["error"]) == ("audio", [], "")
    starts = [piece["start_ms"] for piece in result["audio"]]
    assert starts[0] == 0 and 24000 <= starts[1] <= 25100
    total = 0.0
    for piece in result["audio"]:
        with wave.open(str(tmp_path / "결과" / piece["file"])) as f:
            assert (f.getframerate(), f.getnchannels()) == (16000, 1)
            seconds = f.getnframes() / 16000
            assert abs(piece["start_ms"] / 1000 - total) < 0.01 and seconds <= 28
            total += seconds
    assert abs(total - 60) < 0.2                                # 빠지거나 겹친 곳이 없음


def test_scenes_have_time(tmp_path):
    path = make(tmp_path / "장면.mp4", "-f", "lavfi", "-i", "testsrc=duration=5:size=320x240:rate=10", "-f", "lavfi", "-i", "smptebars=duration=5:size=320x240:rate=10",
                "-filter_complex", "[0:v]trim=0:1,loop=49:1:0,setpts=N/10/TB[a];[1:v]setpts=PTS-STARTPTS[b];[a]trim=duration=5[c];[c][b]concat=n=2:v=1")
    result = run(path, tmp_path)
    assert result["kind"] == "video" and result["audio"] == []
    last = result["images"][-1]
    assert abs(last["start_ms"] - 5000) <= 1000 and abs(last["end_ms"] - 10000) <= 1000
    for image in result["images"]:
        assert os.path.exists(tmp_path / "결과" / image["file"]) and os.path.exists(tmp_path / "결과" / image["preview"])


def test_silence_is_not_sent(tmp_path):
    path = make(tmp_path / "조용.wav", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "5")
    result = run(path, tmp_path)
    assert result["audio"] == [] and result["error"] == ""


@pytest.mark.parametrize("name,data", [("깨짐.mp4", b"not a video"), ("빈.mp3", b""), ("목록.mp4", b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n"),
                                       ("이어붙이기.mp4", b"ffconcat version 1.0\nfile /etc/passwd\n")])
def test_broken_or_tricky_file_gives_reason(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    result = run(tmp_path / name, tmp_path)
    assert result["error"] != "" and "root:" not in json.dumps(result)


def test_missing_ffmpeg_gives_reason(tmp_path):
    path = make(tmp_path / "소리.wav", "-f", "lavfi", "-i", "sine=duration=1")
    assert "ffmpeg" in run(path, tmp_path, ffmpeg="/없는/ffmpeg")["error"]
