import numpy as np

from core.utils import clip, distance, normalize_ratio, sigmoid

MP_TO_68_INDICES = [
    # jaw (0-16)
    162, 234, 93, 58, 172, 136, 149, 148, 152,
    377, 378, 365, 397, 288, 323, 454, 389,

    # right eyebrow (17-21)
    71, 63, 105, 66, 107,

    # left eyebrow (22-26)
    336, 296, 334, 293, 301,

    # nose bridge + lower nose (27-35)
    168, 197, 5, 4, 75, 97, 2, 326, 305,

    # right eye (36-41)
    33, 160, 158, 133, 153, 144,

    # left eye (42-47)
    362, 385, 387, 263, 373, 380,

    # outer lip (48-59)
    61, 39, 37, 0, 267, 269,
    291, 405, 314, 17, 84, 181,

    # inner lip (60-67)
    78, 82, 13, 312, 308, 317, 14, 87,
]

FACIAL_LANDMARKS = {
    # Mouth
    "mouth_left": 61,
    "mouth_right": 291,
    "mouth_upper_center": 13,
    "mouth_lower_center": 14,
    "mouth_upper_left": 78,
    "mouth_upper_right": 308,
    "mouth_lower_left": 87,
    "mouth_lower_right": 317,

    # Left eye
    "left_eye_left": 263,
    "left_eye_right": 362,
    "left_eye_upper": 386,
    "left_eye_lower": 374,

    # Right eye
    "right_eye_left": 33,
    "right_eye_right": 133,
    "right_eye_upper": 159,
    "right_eye_lower": 145,
}


def smilestatus(landmarks478: np.array, face_box, debug=False):
    """Estimate smile intensity from facial landmarks."""
    eps = 1e-6
    _, _, face_w, face_h = face_box

    def safe_norm(value, denom):
        return value / (denom + eps)

    # AU12 focuses on lip corner lift and mouth shape.
    mouth_left = landmarks478[FACIAL_LANDMARKS["mouth_left"]]
    mouth_right = landmarks478[FACIAL_LANDMARKS["mouth_right"]]
    mouth_upper_center = landmarks478[FACIAL_LANDMARKS["mouth_upper_center"]]
    mouth_lower_center = landmarks478[FACIAL_LANDMARKS["mouth_lower_center"]]
    mouth_upper_left = landmarks478[FACIAL_LANDMARKS["mouth_upper_left"]]
    mouth_upper_right = landmarks478[FACIAL_LANDMARKS["mouth_upper_right"]]
    mouth_lower_left = landmarks478[FACIAL_LANDMARKS["mouth_lower_left"]]
    mouth_lower_right = landmarks478[FACIAL_LANDMARKS["mouth_lower_right"]]

    mouth_width = distance(mouth_left, mouth_right)
    mouth_open = distance(mouth_upper_center, mouth_lower_center)

    # Use local lip anchors so open-mouth smiles are not underestimated.
    left_corner_ref_y = (mouth_upper_left[1] + mouth_lower_left[1]) / 2.0
    right_corner_ref_y = (mouth_upper_right[1] + mouth_lower_right[1]) / 2.0

    left_corner_lift = left_corner_ref_y - mouth_left[1]
    right_corner_lift = right_corner_ref_y - mouth_right[1]
    corner_lift = (left_corner_lift + right_corner_lift) / 2.0

    side_mid_y = (
        mouth_upper_left[1] + mouth_upper_right[1] +
        mouth_lower_left[1] + mouth_lower_right[1]
    ) / 4.0
    corner_mid_y = (mouth_left[1] + mouth_right[1]) / 2.0

    # Positive values indicate a stronger upward smile arc.
    smile_arc = side_mid_y - corner_mid_y

    # Keep lip curvature as a weaker supporting cue.
    upper_curve = ((mouth_upper_left[1] + mouth_upper_right[1]) / 2.0) - mouth_upper_center[1]
    lower_curve = mouth_lower_center[1] - ((mouth_lower_left[1] + mouth_lower_right[1]) / 2.0)
    lip_curvature = (upper_curve + lower_curve) / 2.0

    norm_width = safe_norm(mouth_width, face_w)
    norm_open = safe_norm(mouth_open, face_h)
    norm_corner_lift = max(safe_norm(corner_lift, face_h), 0.0)
    norm_smile_arc = max(safe_norm(smile_arc, face_h), 0.0)
    norm_lip_curvature = max(safe_norm(lip_curvature, face_h), 0.0)

    # Wide but nearly closed mouths should not look like strong smiles.
    mouth_open_gate = clip((norm_open - 0.015) / 0.04, 0.0, 1.0)
    effective_width = norm_width * (0.55 + 0.45 * mouth_open_gate)

    # Guard the width/open ratio when the mouth is almost closed.
    if norm_open < 0.015:
        stretch_ratio = 0.0
        stretch_ratio_norm = 0.0
    else:
        stretch_ratio = mouth_width / (mouth_open + eps)
        stretch_ratio_norm = normalize_ratio(stretch_ratio, low=2.0, high=5.5)

    # Favor corner lift and arc more than raw width.
    au12_raw = (
        0.32 * norm_corner_lift +
        0.26 * norm_smile_arc +
        0.18 * norm_lip_curvature +
        0.16 * effective_width +
        0.05 * mouth_open_gate +
        0.03 * stretch_ratio_norm
    )

    au12_score = sigmoid(8.0 * (au12_raw - 0.10))

    # Suppress talking or surprise-like shapes.
    if norm_open > 0.10 and norm_corner_lift < 0.012:
        au12_score *= 0.55

    if norm_open > 0.09 and norm_width < 0.36:
        au12_score *= 0.65

    if norm_open > 0.10 and norm_corner_lift < 0.05 and norm_width < 0.35:
        au12_score *= 0.55

    # Penalize neutral closed-mouth shapes.
    if norm_open < 0.012 and norm_corner_lift < 0.006 and norm_smile_arc < 0.006 and norm_width < 0.38:
        au12_score *= 0.22

    if norm_open < 0.015 and norm_corner_lift < 0.010 and norm_lip_curvature < 0.010 and norm_width < 0.39:
        au12_score *= 0.45

    # Reward stronger smile patterns.
    if norm_open > 0.040 and norm_width > 0.38 and norm_corner_lift > 0.018:
        au12_score += 0.10

    if norm_corner_lift > 0.025 and norm_smile_arc > 0.015:
        au12_score += 0.06

    if norm_open < 0.015 and norm_width > 0.40 and (norm_corner_lift > 0.0035 or norm_smile_arc > 0.0035):
        au12_score += 0.10

    au12_score = clip(au12_score, 0.0, 1.0)

    # AU6 captures cheek raise through eye narrowing.
    left_eye_left = landmarks478[FACIAL_LANDMARKS["left_eye_left"]]
    left_eye_right = landmarks478[FACIAL_LANDMARKS["left_eye_right"]]
    left_eye_upper = landmarks478[FACIAL_LANDMARKS["left_eye_upper"]]
    left_eye_lower = landmarks478[FACIAL_LANDMARKS["left_eye_lower"]]

    right_eye_left = landmarks478[FACIAL_LANDMARKS["right_eye_left"]]
    right_eye_right = landmarks478[FACIAL_LANDMARKS["right_eye_right"]]
    right_eye_upper = landmarks478[FACIAL_LANDMARKS["right_eye_upper"]]
    right_eye_lower = landmarks478[FACIAL_LANDMARKS["right_eye_lower"]]

    left_eye_width = distance(left_eye_left, left_eye_right)
    right_eye_width = distance(right_eye_left, right_eye_right)

    left_eye_open = distance(left_eye_upper, left_eye_lower)
    right_eye_open = distance(right_eye_upper, right_eye_lower)

    left_eye_aspect = left_eye_open / (left_eye_width + eps)
    right_eye_aspect = right_eye_open / (right_eye_width + eps)
    avg_eye_aspect = (left_eye_aspect + right_eye_aspect) / 2.0

    eye_squint_score = clip((0.315 - avg_eye_aspect) / 0.10, 0.0, 1.0)

    eye_symmetry = 1.0 - abs(left_eye_aspect - right_eye_aspect) / (avg_eye_aspect + eps)
    eye_symmetry = clip(eye_symmetry, 0.0, 1.0)

    au6_raw = (
        0.68 * eye_squint_score +
        0.32 * eye_symmetry
    )
    au6_score = sigmoid(6.5 * (au6_raw - 0.42))

    # Strong blinks should not look like smiles.
    blink_threshold = 0.12
    if avg_eye_aspect < blink_threshold:
        au6_score *= 0.35

    # AU6 should be supported by AU12 rather than acting alone.
    au6_support = clip((au12_score - 0.25) / 0.45, 0.0, 1.0)
    au6_score *= 0.35 + 0.65 * au6_support

    if norm_open > 0.10 and norm_width < 0.36:
        au6_score *= 0.75

    au6_score = clip(au6_score, 0.0, 1.0)

    # AU12 is dominant, while AU6 acts as confirmation.
    smile_score = (
        0.84 * au12_score +
        0.08 * au6_score +
        0.08 * (au12_score * au6_score)
    )
    smile_score = clip(smile_score, 0.0, 1.0)

    debug_info = {
        "au12_score": au12_score,
        "au6_score": au6_score,
        "norm_width": norm_width,
        "norm_open": norm_open,
        "norm_corner_lift": norm_corner_lift,
        "norm_smile_arc": norm_smile_arc,
        "norm_lip_curvature": norm_lip_curvature,
        "effective_width": effective_width,
        "mouth_open_gate": mouth_open_gate,
        "stretch_ratio": stretch_ratio,
        "stretch_ratio_norm": stretch_ratio_norm,
        "left_eye_aspect": left_eye_aspect,
        "right_eye_aspect": right_eye_aspect,
        "avg_eye_aspect": avg_eye_aspect,
        "eye_squint_score": eye_squint_score,
        "eye_symmetry": eye_symmetry,
        "au12_raw": au12_raw,
        "au6_raw": au6_raw,
    }

    if not debug:
        return smile_score

    return smile_score, debug_info
