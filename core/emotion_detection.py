from deepface import DeepFace
import numpy as np

def recognize_emotion(img_bgr:np.array):
    result = DeepFace.analyze(
        img_path=img_bgr,
        detector_backend="skip",
        actions=('emotion'),
        enforce_detection=False,
        silent=True,
    )

    return result
