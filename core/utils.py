import math
import subprocess
from pathlib import Path

import ffmpeg  # ffmpeg-python
import pandas as pd


def expand_bounding_box(x1, y1, x2, y2, img_width, img_height, expand_ratio=0.1):
    w = x2 - x1
    h = y2 - y1

    pad_w = int((w * expand_ratio) / 2)
    pad_h = int((h * expand_ratio) / 2)

    new_x1 = max(0, x1 - pad_w)
    new_y1 = max(0, y1 - pad_h)
    new_x2 = min(img_width, x2 + pad_w)
    # Keep the lower expansion smaller to avoid overshooting the chin area.
    new_y2 = min(img_height, y2 + pad_h // 2)

    return new_x1, new_y1, new_x2, new_y2


def crop_img(img, x1, y1, x2, y2):
    return img[y1:y2, x1:x2]


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def clip(x, low=0.0, high=1.0):
    return max(low, min(x, high))


def normalize_ratio(value, low, high):
    if high - low < 1e-6:
        return 0.0
    return clip((value - low) / (high - low), 0.0, 1.0)


def euclidean(p1, p2):
    return math.dist(p1, p2)


def landmark_to_pixel(landmark, width, height):
    x = min(max(int(round(landmark[0])), 0), width - 1)
    y = min(max(int(round(landmark[1])), 0), height - 1)
    return (x, y)


def extract_audio(input_video_path, output_audio_path):
    command = [
        "ffmpeg",
        "-y",
        "-i", input_video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "48000",
        "-ac", "2",
        output_audio_path,
    ]

    try:
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"[OK] Audio extracted successfully: {output_audio_path}")
        return True
    except FileNotFoundError:
        print("[ERROR] FFmpeg was not found. Please install FFmpeg and add it to PATH.")
        return False
    except subprocess.CalledProcessError as e:
        err_msg = e.stderr.decode("utf-8") if e.stderr else str(e)
        print(f"[ERROR] FFmpeg failed while extracting audio: {err_msg}")
        return False


def merge_audio_video(input_video_path, input_audio_path, output_video_path):
    command = [
        "ffmpeg",
        "-y",
        "-i", input_video_path,
        "-i", input_audio_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-ar", "48000",
        "-ac", "2",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_video_path,
    ]

    try:
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"[OK] Video and audio merged successfully: {output_video_path}")
    except FileNotFoundError:
        print("[ERROR] FFmpeg was not found. Please install FFmpeg and add it to PATH.")
    except subprocess.CalledProcessError as e:
        err_msg = e.stderr.decode("utf-8") if e.stderr else str(e)
        print(f"[ERROR] FFmpeg failed while merging media: {err_msg}")


def get_video_duration(filename):
    try:
        probe = ffmpeg.probe(filename)
        format_info = probe.get("format", {})
        duration = format_info.get("duration")

        if duration is not None:
            return float(duration)

        print(f"[WARN] Duration metadata was not found for file: {filename}")
        return None
    except FileNotFoundError:
        print("[ERROR] ffprobe was not found. Please install the full FFmpeg package.")
        return None
    except ffmpeg.Error as e:
        err_msg = e.stderr.decode("utf-8") if e.stderr else str(e)
        print(f"[ERROR] Failed to read video metadata: {err_msg}")
        return None


def calculator_total_score(score_visual_path, score_voice_path):
    """Merge visual and voice scores into the visual output CSV."""
    print("[INFO] Merging visual and voice scores...")
    try:
        score_visual_path = Path(score_visual_path)
        score_voice_path = Path(score_voice_path)

        if not score_visual_path.exists() or not score_voice_path.exists():
            print("[ERROR] Result CSV files from the previous stages were not found.")
            return False

        df_visual = pd.read_csv(score_visual_path)
        df_voice = pd.read_csv(score_voice_path)

        if df_visual.empty or df_voice.empty:
            print("[ERROR] One of the result CSV files is empty.")
            return False

        if "Final_score" not in df_voice.columns or "Score" not in df_visual.columns:
            print("[ERROR] The CSV schema is invalid. Required score columns are missing.")
            return False

        score_voice = df_voice["Final_score"].iloc[0]
        df_visual["Score_voice_visual"] = df_visual["Score"] * 0.7 + score_voice * 0.3

        final_combined_score = None
        if "Frame" in df_visual.columns:
            frame_col = df_visual["Frame"].astype(str).str.strip().str.lower()
            final_mask = frame_col.eq("final score")
            if final_mask.any():
                final_combined_score = float(df_visual.loc[final_mask, "Score_voice_visual"].iloc[0])

        if final_combined_score is None:
            final_combined_score = float(df_visual["Score_voice_visual"].mean())

        df_visual.to_csv(score_visual_path, index=False)
        print("[OK] Score merge completed.")
        print(f"[INFO] Final combined score (visual + voice): {final_combined_score * 100:.4f} %")
        return True
    except Exception as e:
        print(f"[ERROR] Internal error while calculating the final score: {e}")
        return False
