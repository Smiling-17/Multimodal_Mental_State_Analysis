import math

import cv2
import mediapipe as mp
import numpy as np


def normalize_rotation_matrix(R: np.ndarray):
    """Project a near-rotation matrix onto the closest orthonormal matrix."""
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt

    # Keep det(R) positive so the matrix stays a valid rotation.
    if np.linalg.det(R_ortho) < 0:
        U[:, -1] *= -1
        R_ortho = U @ Vt

    return R_ortho


def rotation_matrix_to_euler_xyz(R: np.ndarray):
    """Convert a 3x3 rotation matrix to Euler angles in XYZ order."""
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        # Fall back to a stable solution near gimbal lock.
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0.0

    pitch = math.degrees(x)
    yaw = math.degrees(y)
    roll = math.degrees(z)
    return pitch, yaw, roll


def headpose(landmarker, frame_bgr: np.array):
    """Estimate pitch, yaw, and roll from MediaPipe face geometry."""
    if frame_bgr is None or frame_bgr.size == 0:
        return {
            "success": False,
            "pitch_angle": None,
            "yaw_angle": None,
            "roll_angle": None,
            "rotation_matrix": None,
            "transform_matrix": None,
        }

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    result = landmarker.detect(mp_image)

    if result is None or not result.facial_transformation_matrixes:
        return {
            "success": False,
            "pitch_angle": None,
            "yaw_angle": None,
            "roll_angle": None,
            "rotation_matrix": None,
            "transform_matrix": None,
        }

    T = np.array(result.facial_transformation_matrixes[0], dtype=np.float64)
    T = T.reshape(4, 4)
    R = T[:3, :3].copy()

    # Remove small scale drift before extracting Euler angles.
    R = normalize_rotation_matrix(R)
    pitch, yaw, roll = rotation_matrix_to_euler_xyz(R)

    return {
        "success": True,
        "pitch_angle": float(pitch),
        "yaw_angle": float(yaw),
        "roll_angle": float(roll),
        "rotation_matrix": R,
        "transform_matrix": T,
    }
