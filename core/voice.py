import logging
import shutil
import sys
import warnings
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth
import yaml
from transformers import pipeline
from transformers.utils import logging as transformers_logging

from core.utils import clip


logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*HF Hub.*")
transformers_logging.set_verbosity_error()

try:
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
except Exception:
    pass


VALID_AUDIO_EXTENSIONS = {".mp3", ".wav"}


def get_single_audio_file(audio_dir: Path) -> Path:
    if not audio_dir.exists():
        print(f"[ERROR] Audio input folder not found: {audio_dir}")
        sys.exit(1)

    audio_files = sorted(
        f for f in audio_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_AUDIO_EXTENSIONS
    )

    if len(audio_files) == 0:
        print(f"[ERROR] No valid audio file was found in: {audio_dir}")
        sys.exit(1)
    if len(audio_files) > 1:
        print(f"[ERROR] More than one audio file was found in: {audio_dir}. Keep exactly one file.")
        sys.exit(1)

    return audio_files[0]


with open("./configs/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

AUDIO_FOLDER = Path(config["path"]["audio_folder"])
CHART_FOLDER = Path(config["path"]["chart_folder"])
SCORE_OUTPUT_VOICE = Path(config["path"]["score_output_voice"])

VOICE_WEIGHTS = config["voice"]["voice_weights"]
EMOTION_WEIGHTS = config["voice"]["emotion_weights"]
VOICE_FEATURES_WEIGHTS = config["voice"]["voice_features_weights"]
NORMAL_RANGES = config["voice"]["normal_ranges"]
NORMAL_RANGES["mean_f0"] = (int(NORMAL_RANGES["mean_f0"][0]), int(NORMAL_RANGES["mean_f0"][1]))
NORMAL_RANGES["mean_intensity"] = (int(NORMAL_RANGES["mean_intensity"][0]), int(NORMAL_RANGES["mean_intensity"][1]))
NORMAL_RANGES["speech_rate"] = (int(NORMAL_RANGES["speech_rate"][0]), int(NORMAL_RANGES["speech_rate"][1]))


def extract_features(audio_path, threshold_db=25):
    """Extract basic vocal features and convert them to a deviation score."""
    sound = parselmouth.Sound(audio_path)

    pitch = sound.to_pitch()
    f0_values = pitch.selected_array["frequency"]
    # Zero values correspond to unvoiced frames.
    f0_values = f0_values[f0_values != 0]
    mean_f0 = np.mean(f0_values) if len(f0_values) > 0 else 0

    intensity = sound.to_intensity()
    intensity_values = intensity.values[0]
    mean_intensity = np.mean(intensity_values) if len(intensity_values) > 0 else 0

    speech_rate = len(f0_values) / sound.get_total_duration() if sound.get_total_duration() > 0 else 0

    result = {
        "mean_f0": mean_f0,
        "mean_intensity": mean_intensity,
        "speech_rate": speech_rate,
    }

    percent_feature = 0
    total_feature_weight = float(sum(VOICE_FEATURES_WEIGHTS.values()))
    if total_feature_weight <= 0:
        total_feature_weight = 1.0

    for item in NORMAL_RANGES:
        min_normal, max_normal = NORMAL_RANGES[item]
        value = result[item]
        feature_weight = float(VOICE_FEATURES_WEIGHTS.get(item, 0.0)) / total_feature_weight

        if value < min_normal:
            deviation_score = sqrt((min_normal - value) / min_normal)
        elif value > max_normal:
            deviation_score = ((value - max_normal) / max_normal) ** 2
        else:
            deviation_score = 0.0

        percent_feature += feature_weight * deviation_score

    return clip(round(percent_feature, 4)), result


def emotion_voice(audio_path):
    """Score voice emotion using the configured Hugging Face classifier."""
    classifier = pipeline(
        "audio-classification",
        model="firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3"
    )

    result = classifier(audio_path)
    percent_emotion = 0.0

    for item in result:
        if item["label"] == "sad":
            percent_emotion += item["score"] * EMOTION_WEIGHTS["sad"]
        elif item["label"] == "happy":
            percent_emotion += item["score"] * EMOTION_WEIGHTS["happy"]
        elif item["label"] == "neutral":
            percent_emotion += item["score"] * EMOTION_WEIGHTS["neutral"]
        elif item["label"] == "fearful":
            percent_emotion += item["score"] * EMOTION_WEIGHTS["fearful"]
        elif item["label"] == "angry":
            percent_emotion += item["score"] * EMOTION_WEIGHTS["angry"]
        elif item["label"] == "surprised":
            percent_emotion += item["score"] * EMOTION_WEIGHTS["surprised"]
        elif item["label"] == "disgust":
            percent_emotion += item["score"] * EMOTION_WEIGHTS["disgust"]

    return clip(round(percent_emotion, 4))


def main():
    audio_path = get_single_audio_file(AUDIO_FOLDER)
    print(f"[INFO] Detected audio file: '{audio_path.name}'")

    if CHART_FOLDER.exists():
        shutil.rmtree(CHART_FOLDER)
    CHART_FOLDER.mkdir(parents=True, exist_ok=True)

    print("[INFO] Running vocal feature extraction and emotion scoring...")
    features_score, voice_features = extract_features(str(audio_path))
    emotion_score = emotion_voice(str(audio_path))

    final_score = VOICE_WEIGHTS["emotion"] * emotion_score + VOICE_WEIGHTS["voice_features"] * features_score

    df = pd.DataFrame({
        "Final_score": [final_score],
        "Score_features": [features_score],
        "Score_emotion": [emotion_score],
    })

    SCORE_OUTPUT_VOICE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SCORE_OUTPUT_VOICE, index=False)

    print(f"[OK] Vocal analysis completed. Depression score based on vocal features: {(final_score * 100):.4f} %")

    # Save one chart per feature for portfolio-friendly outputs.
    for feature_name, val in voice_features.items():
        plt.figure(figsize=(6, 4))

        plt.bar(feature_name, val, color="blue", alpha=0.7)
        plt.axhline(y=NORMAL_RANGES[feature_name][0], color="g", linestyle="--", label="Min Normal")
        plt.axhline(y=NORMAL_RANGES[feature_name][1], color="r", linestyle="--", label="Max Normal")

        plt.xlabel("Voice Feature")
        plt.ylabel("Value")
        plt.title(f"Analysis of {feature_name}")
        plt.legend()

        plt.savefig(CHART_FOLDER / f"{feature_name}_plot.png")
        plt.close()


if __name__ == "__main__":
    main()
