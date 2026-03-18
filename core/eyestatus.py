import numpy as np

from core.utils import euclidean, landmark_to_pixel


MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
CLOSE_EAR = 0.18
OPEN_EAR = 0.30
MIN_EYE_WIDTH_PX = 8
MIN_FACE_WIDTH_RATIO = 0.12
MIN_INTEROCULAR_RATIO = 0.06

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

LEFT_FACE_EDGE_IDX = 234
RIGHT_FACE_EDGE_IDX = 454


def extract_points(landmarks478, image_shape, indices):
    h, w = image_shape[:2]
    return [
        landmark_to_pixel(landmarks478[idx], w, h)
        for idx in indices
    ]


def compute_ear(eye_points):
    """Compute the eye aspect ratio from six ordered eye landmarks."""
    p1, p2, p3, p4, p5, p6 = eye_points

    vertical_1 = euclidean(p2, p6)
    vertical_2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)

    if horizontal < 1e-6:
        return None

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return float(ear)


def eye_width_ok(eye_points):
    xs = [p[0] for p in eye_points]
    eye_width = max(xs) - min(xs)
    return eye_width >= MIN_EYE_WIDTH_PX, eye_width


def face_geometry_checks(landmarks478, image_shape):
    """Run simple quality checks on face scale and eye spacing."""
    h, w = image_shape[:2]

    face_left = landmark_to_pixel(
        landmarks478[LEFT_FACE_EDGE_IDX], w, h
    )
    face_right = landmark_to_pixel(
        landmarks478[RIGHT_FACE_EDGE_IDX], w, h
    )

    face_width = euclidean(face_left, face_right)
    face_width_ratio = face_width / max(w, 1)

    left_eye_points = extract_points(landmarks478, image_shape, LEFT_EYE_IDX)
    right_eye_points = extract_points(landmarks478, image_shape, RIGHT_EYE_IDX)

    left_center = tuple(np.mean(np.array(left_eye_points), axis=0))
    right_center = tuple(np.mean(np.array(right_eye_points), axis=0))
    interocular = euclidean(left_center, right_center)
    interocular_ratio = interocular / max(w, 1)

    ok = (
        face_width_ratio >= MIN_FACE_WIDTH_RATIO and
        interocular_ratio >= MIN_INTEROCULAR_RATIO
    )

    debug = {
        "face_width_px": round(face_width, 4),
        "face_width_ratio": round(face_width_ratio, 6),
        "interocular_px": round(interocular, 4),
        "interocular_ratio": round(interocular_ratio, 6),
    }
    return ok, debug


def ear_sanity_ok(ear):
    """Reject clearly broken landmark geometry."""
    if ear is None:
        return False
    return 0.02 <= ear <= 0.60


def ear_to_close_score(ear):
    """Map EAR to a close-eye score in the range [0, 100]."""
    if ear is None:
        return 0.0

    if ear <= CLOSE_EAR:
        return 100.0
    if ear >= OPEN_EAR:
        return 0.0

    ratio = (OPEN_EAR - ear) / (OPEN_EAR - CLOSE_EAR)
    return float(np.clip(ratio * 100.0, 0.0, 100.0))


def fallback_output():
    return {
        "left_eye_status": {"no_glass_eye_close": 0.0},
        "right_eye_status": {"no_glass_eye_close": 0.0},
    }


def eyestatus(landmarks478: np.array, image_bgr: np.array, debug=False):
    """Estimate how closed each eye is from the facial landmarks."""
    if image_bgr is None or image_bgr.size == 0:
        return None

    left_eye_points = extract_points(landmarks478, image_bgr.shape, LEFT_EYE_IDX)
    right_eye_points = extract_points(landmarks478, image_bgr.shape, RIGHT_EYE_IDX)

    left_eye_ok, left_eye_width = eye_width_ok(left_eye_points)
    right_eye_ok, right_eye_width = eye_width_ok(right_eye_points)

    geom_ok, geom_debug = face_geometry_checks(landmarks478, image_bgr.shape)

    left_ear = compute_ear(left_eye_points)
    right_ear = compute_ear(right_eye_points)

    left_ear_ok = ear_sanity_ok(left_ear)
    right_ear_ok = ear_sanity_ok(right_ear)

    if not left_eye_ok or not right_eye_ok:
        out = fallback_output()
        out["debug"] = {
            "reason": "eye_too_small",
            "left_eye_width_px": left_eye_width,
            "right_eye_width_px": right_eye_width,
            "left_eye_points": left_eye_points,
            "right_eye_points": right_eye_points,
            **geom_debug,
        }
        return None

    if not geom_ok:
        out = fallback_output()
        out["debug"] = {
            "reason": "face_geometry_failed",
            "left_eye_points": left_eye_points,
            "right_eye_points": right_eye_points,
            **geom_debug,
        }
        return None

    if not left_ear_ok or not right_ear_ok:
        out = fallback_output()
        out["debug"] = {
            "reason": "ear_sanity_failed",
            "left_ear": None if left_ear is None else round(left_ear, 6),
            "right_ear": None if right_ear is None else round(right_ear, 6),
            "left_eye_points": left_eye_points,
            "right_eye_points": right_eye_points,
            **geom_debug,
        }
        return None

    left_score = ear_to_close_score(left_ear)
    right_score = ear_to_close_score(right_ear)

    eyestatus_score = {
        "left_eye_status": {
            "no_glass_eye_close": round(left_score, 4),
        },
        "right_eye_status": {
            "no_glass_eye_close": round(right_score, 4),
        },
    }

    debug_info = {
        "reason": "ok",
        "left_ear": round(left_ear, 6),
        "right_ear": round(right_ear, 6),
        "left_eye_width_px": left_eye_width,
        "right_eye_width_px": right_eye_width,
        "left_eye_points": left_eye_points,
        "right_eye_points": right_eye_points,
        **geom_debug,
    }

    if not debug:
        return eyestatus_score

    return eyestatus_score, debug_info
