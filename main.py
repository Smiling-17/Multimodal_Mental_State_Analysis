import concurrent.futures
import os
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Union

import yaml

from core.utils import calculator_total_score, extract_audio

with open("./configs/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)


BASE_DIR = Path(__file__).resolve().parent
VALID_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (BASE_DIR / path).resolve()


SCRIPTS = {
    "webcam": "core.webcam",
    "visual": "core.visual",
    "voice": "core.voice",
}

VIDEO_DIR = resolve_path(config["path"]["video_input_folder"])
AUDIO_PATH = resolve_path(config["path"]["audio_folder"]) / config["webcam"]["audio_filename"]
SCORE_VISUAL_PATH = resolve_path(config["path"]["score_output_visual"])
SCORE_VOICE_PATH = resolve_path(config["path"]["score_output_voice"])


def ensure_utf8_output():
    """Force UTF-8 output when the console supports reconfiguration."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def run_script(script_path: Union[str, Path]) -> bool:
    script_text = str(script_path)
    script = Path(script_text)
    run_as_module = not script_text.endswith(".py")

    try:
        print(f"[INFO] Running: {script_text}")
        run_env = os.environ.copy()
        run_env["PYTHONIOENCODING"] = "utf-8"
        run_env["PYTHONPATH"] = str(BASE_DIR) + os.pathsep + run_env.get("PYTHONPATH", "")
        # Keep third-party logs quiet so only stage-level project logs stay visible.
        run_env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        run_env["GLOG_minloglevel"] = "2"
        run_env["ABSL_LOGGING_MIN_LOG_LEVEL"] = "2"
        run_env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        run_env["TRANSFORMERS_VERBOSITY"] = "error"
        run_env["TOKENIZERS_PARALLELISM"] = "false"

        if run_as_module:
            cmd = [sys.executable, "-m", script_text]
        else:
            if not script.is_absolute():
                script = BASE_DIR / script
            if not script.exists():
                print(f"[ERROR] Script not found: {script}")
                return False
            cmd = [sys.executable, str(script)]

        suppressed_lines = deque(maxlen=12)
        with subprocess.Popen(
            cmd,
            cwd=BASE_DIR,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith(("[INFO]", "[OK]", "[WARN]", "[ERROR]")):
                    print(line)
                else:
                    suppressed_lines.append(line)

            return_code = process.wait()

        if return_code != 0:
            print(f"[ERROR] Process failed: {script_text} (exit code: {return_code})")
            if suppressed_lines:
                print(f"[INFO] Last suppressed lines from {script_text}:")
                for line in suppressed_lines:
                    print(f"[DETAIL] {line}")
            return False

        print(f"[OK] Completed: {script_text}")
        return True
    except Exception as e:
        print(f"[ERROR] System error while running {script_text}: {e}")
        return False


def get_single_video_file(video_dir: Path) -> Path:
    video_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(
        f for f in video_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_VIDEO_EXTENSIONS
    )

    if len(videos) == 0:
        raise SystemExit("[ERROR] No valid video file was found. The pipeline has stopped.")
    if len(videos) > 1:
        raise SystemExit("[ERROR] More than one video file was found. Keep exactly one file in the input folder.")

    return videos[0]


def reset_video_input_folder(video_dir: Path):
    if video_dir.exists():
        shutil.rmtree(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Reset video input folder: {video_dir}")


def reset_audio_input_folder(audio_dir: Path):
    if audio_dir.exists():
        shutil.rmtree(audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Reset audio input folder: {audio_dir}")


def main():
    ensure_utf8_output()
    os.system("cls" if os.name == "nt" else "clear")
    print("[INFO] Starting the analysis workflow\n" + "-" * 50)

    while True:
        print("1. Use the camera and microphone directly")
        print("2. Import an existing video from disk")
        choice = input("[INPUT] Select an option (1 or 2): ").strip()

        if choice in {"1", "2"}:
            break
        print("[ERROR] Invalid selection. Please enter 1 or 2.\n")

    if choice == "2":
        input(f"[INPUT] Confirm that exactly one video is in '{VIDEO_DIR}'. Press ENTER to continue.")
        video_path = get_single_video_file(VIDEO_DIR)
        print(f"[INFO] Processing video: {video_path.name}")

        reset_audio_input_folder(AUDIO_PATH.parent)
        if not extract_audio(str(video_path), str(AUDIO_PATH)):
            sys.exit("[ERROR] Audio extraction failed. The pipeline has stopped.")
    else:
        reset_video_input_folder(VIDEO_DIR)
        reset_audio_input_folder(AUDIO_PATH.parent)
        if not run_script(SCRIPTS["webcam"]):
            sys.exit("[ERROR] Webcam capture failed. The pipeline has stopped.")

    print("-" * 50)
    print("[INFO] Running AI analysis in parallel...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_visual = executor.submit(run_script, SCRIPTS["visual"])
        future_voice = executor.submit(run_script, SCRIPTS["voice"])
        success_visual = future_visual.result()
        success_voice = future_voice.result()

    if not (success_visual and success_voice):
        sys.exit("\n[ERROR] The AI analysis stage failed. The pipeline has stopped safely.")

    print("-" * 50)
    if not calculator_total_score(SCORE_VISUAL_PATH, SCORE_VOICE_PATH):
        sys.exit("[ERROR] Score aggregation failed. The pipeline cannot continue.")

    print("-" * 50)
    print("[OK] All pipeline stages completed successfully.")


if __name__ == "__main__":
    main()
