import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("ABSL_LOGGING_MIN_LOG_LEVEL", "2")

import numpy as np
import cv2
import mediapipe as mp
import yaml

with open("./configs/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

MODEL_PATH = config['headpose']['model_path']
NUM_FACES = config['headpose']['num_faces']
MIN_FACE_DETECTION_CONFIDENCE = config['headpose']['min_face_detection_confidence']
MIN_FACE_PRESENCE_CONFIDENCE = config['headpose']['min_face_presence_confidence']

class MediaPipeHeadPoseEstimator:
    def __init__(self, model_path=MODEL_PATH):
        baseOptions = mp.tasks.BaseOptions
        faceLandmarker = mp.tasks.vision.FaceLandmarker
        faceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        visionRunningMode = mp.tasks.vision.RunningMode

        options = faceLandmarkerOptions(
            base_options=baseOptions(model_asset_path=model_path),
            running_mode=visionRunningMode.IMAGE,
            num_faces=NUM_FACES,
            min_face_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=MIN_FACE_PRESENCE_CONFIDENCE,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )

        self.landmarker = faceLandmarker.create_from_options(options)

    def landmark478(self, img_bgr: np.array):
        if img_bgr is None or img_bgr.size == 0:
            return None

        image_height, image_width, _ = img_bgr.shape

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        result = self.landmarker.detect(mp_image)

        if result is None or not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        points = [
            [int(lm.x * image_width), int(lm.y * image_height)] 
            for lm in landmarks
        ]

        return np.array(points, dtype=np.int32)

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
