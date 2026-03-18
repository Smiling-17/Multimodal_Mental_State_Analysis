import os
import textwrap
import threading
import time
import wave

import cv2
import numpy as np
import sounddevice as sd
import yaml
from PIL import Image, ImageDraw, ImageFont

with open("./configs/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

FONT_PATH = config["path"]["font_path"]
VIDEO_FOLDER = config["path"]["video_input_folder"]
AUDIO_FOLDER = config["path"]["audio_folder"]
VIDEO_FILENAME = config["webcam"]["video_filename"]
AUDIO_FILENAME = config["webcam"]["audio_filename"]
DURATION = config["webcam"]["duration"]
FRAME_WIDTH = config["webcam"]["frame_width"]
FRAME_HEIGHT = config["webcam"]["frame_height"]
FPS = config["webcam"]["fps"]
SAMPLE_RATE = config["webcam"]["sample_rate"]
CHANNELS = config["webcam"]["channels"]
BIT_DEPTH = config["webcam"]["bit_depth"]

os.makedirs(VIDEO_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

video_path = os.path.join(VIDEO_FOLDER, VIDEO_FILENAME)
audio_path = os.path.join(AUDIO_FOLDER, AUDIO_FILENAME)

stop_recording = threading.Event()
QUESTIONS = config["questions"]


def draw_question_overlay(img_cv, question_text, hint_text, is_last):
    """Draw the interview question overlay on top of the preview frame."""
    img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil, "RGBA")

    try:
        font_q = ImageFont.truetype(str(FONT_PATH), 32)
        font_h = ImageFont.truetype(str(FONT_PATH), 24)
        font_nav = ImageFont.truetype(str(FONT_PATH), 20)
    except IOError:
        # Fall back to the default font if the configured font is missing.
        font_q = font_h = font_nav = ImageFont.load_default()

    w, h = img_pil.size
    overlay_h = 250
    draw.rectangle(((0, h - overlay_h), (w, h)), fill=(0, 0, 0, 150))

    margin_x = 50
    current_y = h - overlay_h + 20

    q_wrapped = textwrap.fill(question_text, width=80)
    draw.text((margin_x, current_y), q_wrapped, font=font_q, fill=(255, 255, 255, 255))

    current_y += 50
    h_wrapped = textwrap.fill(hint_text, width=100)
    draw.text((margin_x, current_y), h_wrapped, font=font_h, fill=(200, 200, 200, 255))

    nav_text = "Press 'N' for the next question" if not is_last else "No more questions. Press 'Q' to finish."
    draw.text((margin_x, h - 40), nav_text, font=font_nav, fill=(255, 255, 0, 255))

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def record_video():
    """Record webcam video while showing the interview prompt overlay."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not open the camera.")
        stop_recording.set()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, FPS, (actual_width, actual_height))

    start_time = time.time()
    current_q_idx = 0

    try:
        while not stop_recording.is_set():
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Could not read a frame from the camera.")
                stop_recording.set()
                break

            # Save the clean frame to the output video.
            out.write(frame)

            is_last_question = current_q_idx == len(QUESTIONS) - 1
            display_frame = draw_question_overlay(
                frame.copy(),
                QUESTIONS[current_q_idx]["q"],
                QUESTIONS[current_q_idx]["h"],
                is_last_question,
            )

            cv2.imshow("Interview Questions", display_frame)

            elapsed_time = time.time() - start_time
            if elapsed_time > DURATION and is_last_question:
                print("\n[INFO] The last question was completed and the recording time limit was reached.")
                stop_recording.set()
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("n") and not is_last_question:
                current_q_idx += 1
            elif key == ord("q") and is_last_question:
                print("\n[INFO] The user finished the interview and pressed 'q'. Stopping recording.")
                stop_recording.set()
                break
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"[OK] Video saved to: {video_path}")


def record_audio():
    """Record audio until the shared stop event is set."""
    audio_frames = []

    def callback(indata, frames, time_info, status):
        audio_frames.append(indata.copy())

    print("[INFO] Starting audio recording...")

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16", callback=callback):
            while not stop_recording.is_set():
                sd.sleep(100)
    except Exception as e:
        print(f"[ERROR] Audio recording failed: {e}")
        stop_recording.set()

    if not audio_frames:
        return

    print("[INFO] Processing and saving audio...")
    audio_np = np.concatenate(audio_frames, axis=0).astype(np.int16)

    # Apply a fixed gain before writing the WAV file.
    gain_multiplier = 6.32
    audio_np = np.clip(audio_np * gain_multiplier, -32768, 32767).astype(np.int16)

    try:
        with wave.open(audio_path, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(BIT_DEPTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_np.tobytes())
        print(f"[OK] Audio saved to: {audio_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save audio: {e}")


if __name__ == "__main__":
    stop_recording.clear()

    video_thread = threading.Thread(target=record_video)
    audio_thread = threading.Thread(target=record_audio)

    video_thread.start()
    audio_thread.start()

    video_thread.join()
    audio_thread.join()

    print("\n[OK] Video and audio recording completed.")
