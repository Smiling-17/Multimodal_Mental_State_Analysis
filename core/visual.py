import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from core.eyestatus import eyestatus
from core.face_landmarker_task import MediaPipeHeadPoseEstimator
from core.headpose import headpose
from core.skinstatus import dark_circle_score
from core.smiling import smilestatus
from core.utils import clip, crop_img


VALID_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def get_single_video_file(video_dir: Path) -> Path:
    if not video_dir.exists():
        print(f"[ERROR] Video input folder not found: {video_dir}")
        sys.exit(1)

    videos = sorted(
        f for f in video_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_VIDEO_EXTENSIONS
    )

    if len(videos) == 0:
        print(f"[ERROR] No valid video file was found in: {video_dir}")
        sys.exit(1)
    if len(videos) > 1:
        print(f"[ERROR] More than one video file was found in: {video_dir}. Keep exactly one file.")
        sys.exit(1)

    return videos[0]


def get_face(image_path: Path):
    # Import lazily so the module stays lightweight when only helpers are used.
    from core.face_detection import detection

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return None

    bboxes = detection(img_bgr)
    if len(bboxes) != 1:
        return None

    x1, y1, x2, y2 = map(int, bboxes[0])
    return crop_img(img_bgr, x1, y1, x2, y2)


def analyze_face(img_bgr_crop, model):
    # Import lazily to avoid loading DeepFace until it is needed.
    from core.emotion_detection import recognize_emotion

    if img_bgr_crop is None:
        return None

    landmark478 = model.landmark478(img_bgr_crop)
    if landmark478 is None or len(landmark478) < 468:
        return None

    emotion = recognize_emotion(img_bgr_crop)[0]["emotion"]
    emotion_score = FACE_WEIGHTS["emotion"] * (
        EMOTION_WEIGHTS["sadness"] * emotion["sad"] +
        EMOTION_WEIGHTS["happiness"] * emotion["happy"] +
        EMOTION_WEIGHTS["neutral"] * emotion["neutral"] +
        EMOTION_WEIGHTS["fear"] * emotion["fear"]
    ) / 100
    emotion_score = float(emotion_score)

    no_smiling_score = FACE_WEIGHTS["smiling"] * (
        1 - smilestatus(landmark478, face_box=(0, 0, img_bgr_crop.shape[1], img_bgr_crop.shape[0]))
    )

    eye_status = eyestatus(landmark478, img_bgr_crop)
    eyestatus_score = 0.0
    if eye_status is not None:
        eyestatus_score = FACE_WEIGHTS["eyestatus"] * (
            EYESTATUS_WEIGHTS["no_glass_eye_close"] * eye_status["left_eye_status"]["no_glass_eye_close"] +
            EYESTATUS_WEIGHTS["no_glass_eye_close"] * eye_status["right_eye_status"]["no_glass_eye_close"]
        ) / 100

    head_pose = headpose(model.landmarker, img_bgr_crop)
    headpose_score = 0.0
    if head_pose["success"]:
        headpose_score = FACE_WEIGHTS["headpose"] * (
            HEADPOSE_WEIGHTS["pitch"] * abs(head_pose["pitch_angle"]) +
            HEADPOSE_WEIGHTS["yaw"] * abs(head_pose["yaw_angle"])
        ) / 180

    skinstatus = dark_circle_score(img_bgr_crop, landmark478)
    skinstatus_score = 0.0
    if skinstatus is not None:
        skinstatus_score = FACE_WEIGHTS["skinstatus"] * (
            SKINSTATUS_WEIGHTS["dark_circle"] * skinstatus
        ) / 100

    emotion_score = clip(round(emotion_score, 4))
    no_smiling_score = clip(round(no_smiling_score, 4))
    eyestatus_score = clip(round(eyestatus_score, 4))
    headpose_score = clip(round(headpose_score, 4))
    skinstatus_score = clip(round(skinstatus_score, 4))

    total_score = emotion_score + no_smiling_score + eyestatus_score + headpose_score + skinstatus_score
    return clip(round(total_score, 2))


def fill_missing_scores(scores):
    """Replace zero placeholders with local averages when possible."""
    if not scores:
        return scores

    scores = [float(s) for s in scores]
    n = len(scores)

    if n == 1:
        return scores

    if n == 2:
        if scores[0] == 0.0 and scores[1] != 0.0:
            scores[0] = scores[1]
        if scores[1] == 0.0 and scores[0] != 0.0:
            scores[1] = scores[0]
        return scores

    if scores[0] == 0.0:
        scores[0] = float(np.mean([scores[1], scores[2]]))
    if scores[-1] == 0.0:
        scores[-1] = float(np.mean([scores[-2], scores[-3]]))

    for i in range(1, n - 1):
        if scores[i] == 0.0:
            scores[i] = float(np.mean([scores[i - 1], scores[i + 1]]))

    return scores


with open("./configs/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

FACE_WEIGHTS = config["visual"]["face_weights"]
EMOTION_WEIGHTS = config["visual"]["emotion_weights"]
HEADPOSE_WEIGHTS = config["visual"]["headpose_weights"]
SKINSTATUS_WEIGHTS = config["visual"]["skinstatus_weights"]
EYESTATUS_WEIGHTS = config["visual"]["eyestatus_weights"]
FRAME_SAMPLE_INTERVAL_SEC = float(config["visual"].get("frame_sample_interval_sec", 0.5))
TOP_K_FRAMES = int(config["visual"].get("top_k_frames", 30))
if TOP_K_FRAMES <= 0:
    TOP_K_FRAMES = 30

VIDEO_INPUT_FOLDER = Path(config["path"]["video_input_folder"])
FRAME_OUTPUT_FOLDER = Path(config["path"]["frame_output_folder"])
SCORE_OUTPUT_FILE = Path(config["path"]["score_output_visual"])


def main():
    video_path = get_single_video_file(VIDEO_INPUT_FOLDER)
    print(f"[INFO] Detected video file: '{video_path.name}'")

    if FRAME_OUTPUT_FOLDER.exists():
        shutil.rmtree(FRAME_OUTPUT_FOLDER)
    FRAME_OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        print("[WARN] Invalid FPS detected. Using fallback FPS = 25.")
        fps = 25.0

    frame_interval = max(1, int(fps * FRAME_SAMPLE_INTERVAL_SEC))
    frame_count = 0
    saved_frames_path = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            frame_filename = FRAME_OUTPUT_FOLDER / f"frame_{len(saved_frames_path)}.jpg"
            cv2.imwrite(str(frame_filename), frame)
            saved_frames_path.append(frame_filename)

        frame_count += 1

    cap.release()

    if len(saved_frames_path) == 0:
        print("[ERROR] No frames were extracted from the input video. Please verify the source file.")
        sys.exit(1)

    print(
        f"[INFO] Extracted {len(saved_frames_path)} sampled frames "
        f"(interval: {FRAME_SAMPLE_INTERVAL_SEC:.2f}s)."
    )

    model = MediaPipeHeadPoseEstimator()
    try:
        scores = []
        for frame_path in saved_frames_path:
            img_bgr_crop = get_face(frame_path)
            if img_bgr_crop is None:
                scores.append(0.0)
                continue

            score = analyze_face(img_bgr_crop, model)
            scores.append(score if score is not None else 0.0)
    finally:
        model.close()

    scores = fill_missing_scores(scores)
    scores_sorted = sorted(scores, reverse=True)
    top_k = min(TOP_K_FRAMES, len(scores_sorted))
    top_scores = scores_sorted[:top_k]
    final_score = float(np.mean(top_scores)) if top_scores else 0.0

    print(f"[INFO] Using the top {top_k} frame scores for the final facial score.")

    SCORE_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"Frame": [f"frame_{i}" for i in range(len(scores))], "Score": scores})
    df.loc[len(df)] = ["Final Score", final_score]
    df.to_csv(SCORE_OUTPUT_FILE, index=False)

    print(f"[OK] Facial analysis completed. Depression score based on facial features: {(final_score * 100):.4f} %")


if __name__ == "__main__":
    main()
