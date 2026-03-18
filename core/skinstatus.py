import math

import cv2
import numpy as np


LEFT_EYE_ALL = [
    33, 133, 160, 159, 158, 157, 173, 246,
    7, 163, 144, 145, 153, 154, 155,
]

RIGHT_EYE_ALL = [
    362, 263, 387, 386, 385, 384, 398, 466,
    249, 390, 373, 374, 380, 381, 382,
]

LEFT_LOWER_EYELID = [33, 7, 163, 144, 145, 153, 154, 155, 133]
RIGHT_LOWER_EYELID = [362, 382, 381, 380, 374, 373, 390, 249, 263]

FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109,
]


def normalize_lighting_to_lab(image_bgr):
    """Normalize face lighting in LAB space before scoring."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_equalized = clahe.apply(l_channel)

    lab_equalized = cv2.merge([l_equalized, a_channel, b_channel])
    bgr_equalized = cv2.cvtColor(lab_equalized, cv2.COLOR_LAB2BGR)
    lab_equalized = cv2.cvtColor(bgr_equalized, cv2.COLOR_BGR2LAB)

    return bgr_equalized, lab_equalized


def build_face_mask(image_shape, landmarks):
    """Build a face mask from the oval landmarks."""
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)

    face_poly = landmarks[FACE_OVAL_IDX]
    hull = cv2.convexHull(face_poly)
    cv2.fillConvexPoly(mask, hull, 255)

    return mask


def build_curved_side_rois(image_shape, landmarks, lower_eyelid_idx, eye_all_idx, face_mask, side_name):
    """Build curved under-eye and cheek regions for one side of the face."""
    h, w = image_shape

    eye_pts = landmarks[eye_all_idx]
    lower_pts = landmarks[lower_eyelid_idx].astype(np.float32)

    x_min, y_min, box_w, box_h = cv2.boundingRect(eye_pts)
    x_max = x_min + box_w
    y_max = y_min + box_h

    eye_cx = float(np.mean(eye_pts[:, 0]))
    eye_cy = float(np.mean(eye_pts[:, 1]))
    face_cx = float(np.mean(landmarks[:, 0]))

    eye_width = float(max(1.0, x_max - x_min))
    eye_height = float(max(1.0, y_max - y_min))

    under_offset_top = max(2.0, 0.18 * eye_height)
    under_offset_bottom = max(6.0, 0.90 * eye_height)

    cheek_offset_top = max(8.0, 1.05 * eye_height)
    cheek_offset_bottom = max(14.0, 2.20 * eye_height)

    under_curve = resample_curve(lower_pts, 25)
    cheek_curve = resample_curve(lower_pts, 25)

    under_top = under_curve.copy()
    under_bottom = under_curve.copy()
    under_top[:, 1] += under_offset_top
    under_bottom[:, 1] += under_offset_bottom

    under_top[:, 0] = shrink_expand_x(under_top[:, 0], eye_cx, 0.96)
    under_bottom[:, 0] = shrink_expand_x(under_bottom[:, 0], eye_cx, 0.93)

    cheek_top = cheek_curve.copy()
    cheek_bottom = cheek_curve.copy()
    cheek_top[:, 1] += cheek_offset_top
    cheek_bottom[:, 1] += cheek_offset_bottom

    cheek_top[:, 0] = shrink_expand_x(cheek_top[:, 0], eye_cx, 1.08)
    cheek_bottom[:, 0] = shrink_expand_x(cheek_bottom[:, 0], eye_cx, 1.18)

    outward = -0.08 * eye_width if eye_cx < face_cx else 0.08 * eye_width
    cheek_top[:, 0] += outward
    cheek_bottom[:, 0] += outward

    under_poly = np.vstack([under_top, under_bottom[::-1]])
    cheek_poly = np.vstack([cheek_top, cheek_bottom[::-1]])

    under_poly = clip_poly(under_poly, w, h)
    cheek_poly = clip_poly(cheek_poly, w, h)

    under_mask = np.zeros((h, w), dtype=np.uint8)
    cheek_mask = np.zeros((h, w), dtype=np.uint8)

    if len(under_poly) >= 3:
        cv2.fillPoly(under_mask, [under_poly.astype(np.int32)], 255)
    if len(cheek_poly) >= 3:
        cv2.fillPoly(cheek_mask, [cheek_poly.astype(np.int32)], 255)

    under_mask = cv2.bitwise_and(under_mask, face_mask)
    cheek_mask = cv2.bitwise_and(cheek_mask, face_mask)

    eye_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(eye_mask, cv2.convexHull(eye_pts.astype(np.int32)), 255)

    kernel_eye = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eye_mask = cv2.dilate(eye_mask, kernel_eye, iterations=1)

    under_mask = cv2.bitwise_and(under_mask, cv2.bitwise_not(eye_mask))
    cheek_mask = cv2.bitwise_and(cheek_mask, cv2.bitwise_not(eye_mask))
    cheek_mask = cv2.bitwise_and(cheek_mask, cv2.bitwise_not(under_mask))

    kernel_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    under_mask = cv2.morphologyEx(under_mask, cv2.MORPH_OPEN, kernel_smooth)
    cheek_mask = cv2.morphologyEx(cheek_mask, cv2.MORPH_OPEN, kernel_smooth)

    eye_info = {
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max,
        "box_w": eye_width,
        "box_h": eye_height,
        "eye_cx": eye_cx,
        "eye_cy": eye_cy,
        "side_name": side_name,
    }

    return under_mask, cheek_mask, eye_info


def build_rect_fallback_rois(image_shape, landmarks, eye_indices, face_mask, side_name):
    """Build simpler rectangular ROIs when the curved version fails."""
    h, w = image_shape

    eye_pts = landmarks[eye_indices]
    x_min, y_min, box_w, box_h = cv2.boundingRect(eye_pts)
    x_max = x_min + box_w
    y_max = y_min + box_h

    eye_cx = 0.5 * (x_min + x_max)
    eye_cy = 0.5 * (y_min + y_max)
    face_cx = float(np.mean(landmarks[:, 0]))

    under_x1 = int(x_min + 0.02 * box_w)
    under_x2 = int(x_max - 0.02 * box_w)
    under_y1 = int(y_max + 0.10 * box_h)
    under_y2 = int(y_max + 1.05 * box_h)

    outward = -0.08 * box_w if eye_cx < face_cx else 0.08 * box_w
    cheek_x1 = int(x_min + outward - 0.05 * box_w)
    cheek_x2 = int(x_max + outward + 0.05 * box_w)
    cheek_y1 = int(y_max + 1.10 * box_h)
    cheek_y2 = int(y_max + 2.40 * box_h)

    under_x1, under_x2 = clamp_pair(under_x1, under_x2, 0, w - 1)
    under_y1, under_y2 = clamp_pair(under_y1, under_y2, 0, h - 1)
    cheek_x1, cheek_x2 = clamp_pair(cheek_x1, cheek_x2, 0, w - 1)
    cheek_y1, cheek_y2 = clamp_pair(cheek_y1, cheek_y2, 0, h - 1)

    under_mask = np.zeros((h, w), dtype=np.uint8)
    cheek_mask = np.zeros((h, w), dtype=np.uint8)

    if under_x2 > under_x1 and under_y2 > under_y1:
        cv2.rectangle(under_mask, (under_x1, under_y1), (under_x2, under_y2), 255, -1)

    if cheek_x2 > cheek_x1 and cheek_y2 > cheek_y1:
        cv2.rectangle(cheek_mask, (cheek_x1, cheek_y1), (cheek_x2, cheek_y2), 255, -1)

    under_mask = cv2.bitwise_and(under_mask, face_mask)
    cheek_mask = cv2.bitwise_and(cheek_mask, face_mask)

    eye_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(eye_mask, cv2.convexHull(eye_pts.astype(np.int32)), 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eye_mask = cv2.dilate(eye_mask, kernel, iterations=1)

    under_mask = cv2.bitwise_and(under_mask, cv2.bitwise_not(eye_mask))
    cheek_mask = cv2.bitwise_and(cheek_mask, cv2.bitwise_not(eye_mask))
    cheek_mask = cv2.bitwise_and(cheek_mask, cv2.bitwise_not(under_mask))

    eye_info = {
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max,
        "box_w": float(box_w),
        "box_h": float(box_h),
        "eye_cx": float(eye_cx),
        "eye_cy": float(eye_cy),
        "side_name": side_name,
    }

    return under_mask, cheek_mask, eye_info


def compute_side_features(lab_img, under_mask, cheek_mask):
    """Extract under-eye contrast and texture features for one face side."""
    l_channel, a_channel, b_channel = cv2.split(lab_img)

    under_px = under_mask > 0
    cheek_px = cheek_mask > 0

    n_under = int(np.count_nonzero(under_px))
    n_cheek = int(np.count_nonzero(cheek_px))

    if n_under < 10 or n_cheek < 10:
        raise ValueError(f"ROI too small or invalid. under={n_under}, cheek={n_cheek}")

    l_under = trimmed_mean(l_channel[under_px], 0.10)
    l_cheek = trimmed_mean(l_channel[cheek_px], 0.10)

    a_under = trimmed_mean(a_channel[under_px], 0.10)
    a_cheek = trimmed_mean(a_channel[cheek_px], 0.10)

    b_under = trimmed_mean(b_channel[under_px], 0.10)
    b_cheek = trimmed_mean(b_channel[cheek_px], 0.10)

    std_under = float(np.std(l_channel[under_px]))
    std_cheek = float(np.std(l_channel[cheek_px]))

    # Contrast between the under-eye area and the cheek reference.
    darkness_ratio = max(0.0, (l_cheek - l_under) / (l_cheek + 1e-6))
    darkness_boost = min(1.0, math.sqrt(darkness_ratio))

    # Estimate how much of the under-eye ROI is consistently dark.
    cheek_std = float(np.std(l_channel[cheek_px]))
    delta = max(10.0, 0.85 * cheek_std, 0.12 * l_cheek)
    threshold_l = l_cheek - delta

    dark_region_mask = np.zeros_like(under_mask, dtype=np.uint8)
    under_l = l_channel[under_px]
    q25 = np.percentile(under_l, 25)

    dark_condition = (l_channel < threshold_l) & (l_channel < q25) & under_px
    dark_region_mask[dark_condition] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark_region_mask = cv2.morphologyEx(dark_region_mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_region_mask, connectivity=8)
    cleaned_dark = np.zeros_like(dark_region_mask)

    min_area = max(6, int(0.02 * n_under))
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned_dark[labels == i] = 255

    area_ratio = float(np.count_nonzero(cleaned_dark) / max(n_under, 1))
    area_ratio = float(np.clip(area_ratio, 0.0, 1.0))

    # Color distance helps capture dark-circle hue changes.
    delta_e = math.sqrt(
        (l_under - l_cheek) ** 2 +
        (a_under - a_cheek) ** 2 +
        (b_under - b_cheek) ** 2
    )
    delta_e_norm = min(delta_e / 32.0, 1.0)

    # Texture difference helps separate shadows from flat skin.
    texture_diff = max(0.0, std_under - std_cheek)
    texture_norm = min(texture_diff / 14.0, 1.0)

    side_score = (
        0.52 * darkness_boost +
        0.12 * area_ratio +
        0.26 * delta_e_norm +
        0.10 * texture_norm
    )
    side_score = float(np.clip(side_score, 0.0, 1.0))

    if area_ratio > 0.85 and darkness_ratio < 0.50:
        side_score *= 0.88

    if area_ratio < 0.18 and darkness_ratio < 0.08 and delta_e_norm < 0.18:
        side_score *= 0.55

    if darkness_ratio < 0.03 and area_ratio < 0.08 and delta_e_norm < 0.10:
        side_score = min(side_score, 0.12)

    features = {
        "l_under": float(l_under),
        "l_cheek": float(l_cheek),
        "a_under": float(a_under),
        "a_cheek": float(a_cheek),
        "b_under": float(b_under),
        "b_cheek": float(b_cheek),
        "std_under": std_under,
        "std_cheek": std_cheek,
        "darkness_ratio": float(darkness_ratio),
        "area_ratio": float(area_ratio),
        "delta_e_norm": float(delta_e_norm),
        "texture_norm": float(texture_norm),
        "threshold_l": float(threshold_l),
        "side_score_0_1": float(side_score),
        "valid_pixels_under": n_under,
        "valid_pixels_cheek": n_cheek,
    }

    return features, cleaned_dark


def estimate_confidence(
    image_bgr,
    landmarks,
    face_mask,
    left_under_mask,
    left_cheek_mask,
    right_under_mask,
    right_cheek_mask,
    left_eye_info,
    right_eye_info,
):
    """Estimate confidence from face scale, blur, roll, and symmetry cues."""
    confidence = 1.0

    xs = landmarks[:, 0]
    ys = landmarks[:, 1]
    face_w = float(xs.max() - xs.min())
    face_h = float(ys.max() - ys.min())
    min_dim = min(face_w, face_h)

    if min_dim < 110:
        confidence *= 0.55
    elif min_dim < 160:
        confidence *= 0.75
    elif min_dim < 220:
        confidence *= 0.88

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    face_gray = gray[face_mask > 0]
    if face_gray.size > 0:
        lap_var = cv2.Laplacian(face_gray, cv2.CV_64F).var()
        if lap_var < 18:
            confidence *= 0.50
        elif lap_var < 35:
            confidence *= 0.68
        elif lap_var < 70:
            confidence *= 0.84

    left_cy = left_eye_info["eye_cy"]
    right_cy = right_eye_info["eye_cy"]
    inter_eye_dist = abs(left_eye_info["eye_cx"] - right_eye_info["eye_cx"]) + 1e-6
    roll_proxy = abs(left_cy - right_cy) / inter_eye_dist

    if roll_proxy > 0.12:
        confidence *= 0.68
    elif roll_proxy > 0.07:
        confidence *= 0.85

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]

    left_cheek_l = l_channel[left_cheek_mask > 0]
    right_cheek_l = l_channel[right_cheek_mask > 0]

    if left_cheek_l.size > 20 and right_cheek_l.size > 20:
        left_median = float(np.median(left_cheek_l))
        right_median = float(np.median(right_cheek_l))
        asym = abs(left_median - right_median) / (max(left_median, right_median) + 1e-6)

        if asym > 0.22:
            confidence *= 0.60
        elif asym > 0.14:
            confidence *= 0.80

    for eye_info in [left_eye_info, right_eye_info]:
        eye_ratio = eye_info["box_h"] / max(eye_info["box_w"], 1e-6)
        if eye_ratio < 0.08:
            confidence *= 0.60
        elif eye_ratio < 0.12:
            confidence *= 0.82

    return float(np.clip(confidence, 0.0, 1.0))


def draw_debug(
    image_bgr,
    left_under_mask,
    left_cheek_mask,
    right_under_mask,
    right_cheek_mask,
    left_dark_mask,
    right_dark_mask,
    landmarks,
    score_0_100,
    confidence,
    left_score,
    right_score,
):
    """Overlay ROIs and dark regions for visual debugging."""
    dbg = image_bgr.copy()

    dbg = overlay_mask(dbg, left_under_mask, (0, 0, 255), 0.24)
    dbg = overlay_mask(dbg, left_cheek_mask, (0, 255, 255), 0.18)
    dbg = overlay_mask(dbg, right_under_mask, (255, 0, 0), 0.24)
    dbg = overlay_mask(dbg, right_cheek_mask, (0, 255, 0), 0.18)

    dbg = overlay_mask(dbg, left_dark_mask, (0, 0, 160), 0.55)
    dbg = overlay_mask(dbg, right_dark_mask, (160, 0, 0), 0.55)

    for idx in LEFT_LOWER_EYELID + RIGHT_LOWER_EYELID:
        x, y = landmarks[idx]
        cv2.circle(dbg, (int(x), int(y)), 2, (255, 255, 255), -1)

    txt1 = f"DarkCircle Score: {score_0_100:.2f}/100"
    txt2 = f"Confidence: {confidence:.2f} | Left: {left_score:.3f} | Right: {right_score:.3f}"

    cv2.putText(dbg, txt1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(dbg, txt2, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    return dbg


def trimmed_mean(values, trim_ratio=0.10):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return 0.0

    values = np.sort(values)
    n = len(values)
    k = int(n * trim_ratio)

    if 2 * k >= n:
        return float(np.mean(values))

    return float(np.mean(values[k:n - k]))


def overlay_mask(image_bgr, mask, color, alpha=0.25):
    out = image_bgr.copy()
    overlay = image_bgr.copy()
    overlay[mask > 0] = color
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    return out


def clip_poly(poly, w, h):
    poly = poly.copy()
    poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, h - 1)
    return poly.astype(np.float32)


def shrink_expand_x(x_values, center, scale):
    return (x_values - center) * scale + center


def resample_curve(points, n_points=25):
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 2:
        return points.copy()

    d = np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1))
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = s[-1]

    if total < 1e-6:
        return np.repeat(points[:1], n_points, axis=0)

    target = np.linspace(0.0, total, n_points)
    x_new = np.interp(target, s, points[:, 0])
    y_new = np.interp(target, s, points[:, 1])

    return np.stack([x_new, y_new], axis=1).astype(np.float32)


def clamp_pair(a, b, low, high):
    a = max(low, min(a, high))
    b = max(low, min(b, high))
    if b < a:
        a, b = b, a
    return a, b


def dark_circle_score(image_bgr, landmarks478, return_debug=False):
    """Estimate dark-circle severity on a 0-100 scale."""
    if image_bgr is None or image_bgr.size == 0:
        return None

    if landmarks478 is None:
        return None

    landmarks478 = np.asarray(landmarks478, dtype=np.int32)
    if landmarks478.ndim != 2 or landmarks478.shape[1] != 2:
        return None
    if landmarks478.shape[0] < 468:
        return None

    h, w = image_bgr.shape[:2]
    if h < 80 or w < 80:
        return None

    norm_bgr, lab = normalize_lighting_to_lab(image_bgr)
    face_mask = build_face_mask((h, w), landmarks478)

    try:
        left_under_mask, left_cheek_mask, left_eye_info = build_curved_side_rois(
            (h, w), landmarks478, LEFT_LOWER_EYELID, LEFT_EYE_ALL, face_mask, "left"
        )
        right_under_mask, right_cheek_mask, right_eye_info = build_curved_side_rois(
            (h, w), landmarks478, RIGHT_LOWER_EYELID, RIGHT_EYE_ALL, face_mask, "right"
        )

        left_features, left_dark_mask = compute_side_features(lab, left_under_mask, left_cheek_mask)
        right_features, right_dark_mask = compute_side_features(lab, right_under_mask, right_cheek_mask)
    except Exception:
        # Fall back to box ROIs when the curved geometry is unstable.
        left_under_mask, left_cheek_mask, left_eye_info = build_rect_fallback_rois(
            (h, w), landmarks478, LEFT_EYE_ALL, face_mask, "left"
        )
        right_under_mask, right_cheek_mask, right_eye_info = build_rect_fallback_rois(
            (h, w), landmarks478, RIGHT_EYE_ALL, face_mask, "right"
        )

        left_features, left_dark_mask = compute_side_features(lab, left_under_mask, left_cheek_mask)
        right_features, right_dark_mask = compute_side_features(lab, right_under_mask, right_cheek_mask)

    confidence = estimate_confidence(
        norm_bgr,
        landmarks478,
        face_mask,
        left_under_mask,
        left_cheek_mask,
        right_under_mask,
        right_cheek_mask,
        left_eye_info,
        right_eye_info,
    )

    left_score = left_features["side_score_0_1"]
    right_score = right_features["side_score_0_1"]

    strong_eye = max(left_score, right_score)
    weak_eye = min(left_score, right_score)
    base = 0.65 * strong_eye + 0.35 * weak_eye

    symmetry = 1.0 - min(abs(left_score - right_score) / 0.35, 1.0)

    left_eye_ratio = left_eye_info["box_h"] / max(left_eye_info["box_w"], 1e-6)
    right_eye_ratio = right_eye_info["box_h"] / max(right_eye_info["box_w"], 1e-6)
    eye_open_ratio = 0.5 * (left_eye_ratio + right_eye_ratio)

    expression_penalty = 1.0
    if eye_open_ratio < 0.11:
        expression_penalty = 0.65
    elif eye_open_ratio < 0.14:
        expression_penalty = 0.80

    final_0_1 = np.clip(
        base * (0.92 + 0.08 * symmetry) * (confidence ** 0.85) * expression_penalty,
        0.0,
        1.0,
    )

    score_0_100 = float(100.0 * (final_0_1 ** 0.78))

    debug_image = None
    if return_debug:
        debug_image = draw_debug(
            norm_bgr,
            left_under_mask,
            left_cheek_mask,
            right_under_mask,
            right_cheek_mask,
            left_dark_mask,
            right_dark_mask,
            landmarks478,
            score_0_100,
            confidence,
            left_score,
            right_score,
        )

        return {
            "score_0_100": score_0_100,
            "confidence": confidence,
            "left_score": left_score,
            "right_score": right_score,
            "left_features": left_features,
            "right_features": right_features,
            "debug_image": debug_image,
        }

    return score_0_100
