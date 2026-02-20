"""
analyzer.py

Face Geometry Analysis Engine.

Computes geometric metrics from MediaPipe FaceMesh pixel landmarks.
No drawing occurs here — purely numeric computation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ──────────────────────────────────────────────────────────────────────── #
# Landmark index constants (MediaPipe 468-point topology)                  #
# ──────────────────────────────────────────────────────────────────────── #

# Face bounding anchors
_FACE_TOP    = 10
_FACE_BOTTOM = 152
_FACE_LEFT   = 234   # left cheekbone edge (from model's POV)
_FACE_RIGHT  = 454   # right cheekbone edge

# Jaw width (wider than cheekbones — used for shape classification)
_JAW_LEFT  = 172
_JAW_RIGHT = 397

# Forehead width
_FORE_LEFT  = 103
_FORE_RIGHT = 332

# Right eye  (viewer's left — typically index-33 side)
_R_EYE_OUTER  = 33
_R_EYE_INNER  = 133
_R_EYE_TOP    = 159
_R_EYE_BOTTOM = 145

# Left eye  (viewer's right — typically index-263 side)
_L_EYE_OUTER  = 263
_L_EYE_INNER  = 362
_L_EYE_TOP    = 386
_L_EYE_BOTTOM = 374

# Nose
_NOSE_BRIDGE = 168   # nasion
_NOSE_TIP    = 1     # pronasale
_NOSE_L_ALAR = 218   # left alar base
_NOSE_R_ALAR = 438   # right alar base

# Mouth / lips
_MOUTH_LEFT      = 61    # left commissure
_MOUTH_RIGHT     = 291   # right commissure
_UPPER_LIP_TOP   = 0     # upper vermillion border centre
_LOWER_LIP_BOT   = 17    # lower vermillion border centre


# ──────────────────────────────────────────────────────────────────────── #
# Helper                                                                   #
# ──────────────────────────────────────────────────────────────────────── #

def distance(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    """
    Euclidean distance between two (x, y) pixel points.

    Parameters
    ----------
    p1, p2:
        (x, y) integer pixel coordinates.

    Returns
    -------
    float
        Straight-line distance in pixels.
    """
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.sqrt(dx * dx + dy * dy)


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Return numerator / denominator, or 0.0 when denominator ≈ 0."""
    return numerator / denominator if denominator > 1e-6 else 0.0


# ──────────────────────────────────────────────────────────────────────── #
# Result container                                                          #
# ──────────────────────────────────────────────────────────────────────── #

@dataclass
class FaceMetrics:
    """All computed metrics for a single frame, ready for display."""
    face_aspect_ratio:    float = 0.0
    face_shape:           str   = "—"
    eye_aspect_ratio:     float = 0.0
    eye_size:             str   = "—"
    interocular_ratio:    float = 0.0
    nose_length_ratio:    float = 0.0
    nose_width_ratio:     float = 0.0
    lip_thickness_ratio:  float = 0.0
    symmetry_score:       float = 0.0
    golden_ratio_score:   float = 0.0


# ──────────────────────────────────────────────────────────────────────── #
# Analyzer                                                                  #
# ──────────────────────────────────────────────────────────────────────── #

class FaceAnalyzer:
    """
    Computes geometric face metrics from a list of pixel-space landmarks.

    All public methods accept the ``landmarks`` list returned by
    ``FaceDetector.process()`` — a list of (x, y) tuples with one entry
    per MediaPipe landmark (up to 478 with refinement, 468 base).

    No OpenCV drawing is performed here.
    """

    # Golden ratio constant
    _PHI: float = 1.6180339887

    # ------------------------------------------------------------------ #
    # 1. Face aspect ratio                                                 #
    # ------------------------------------------------------------------ #

    def get_face_aspect_ratio(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Ratio of face height to face width.

        height = distance(top-of-forehead, chin)
        width  = distance(left-cheekbone,  right-cheekbone)
        """
        h = distance(landmarks[_FACE_TOP],   landmarks[_FACE_BOTTOM])
        w = distance(landmarks[_FACE_LEFT],  landmarks[_FACE_RIGHT])
        return _safe_ratio(h, w)

    # ------------------------------------------------------------------ #
    # 2. Face shape classification                                         #
    # ------------------------------------------------------------------ #

    def classify_face_shape(self, landmarks: list[tuple[int, int]]) -> str:
        """
        Classify face shape from geometric proportions.

        Returns one of: Oval, Round, Oblong, Square, Heart, Diamond
        """
        face_h   = distance(landmarks[_FACE_TOP],    landmarks[_FACE_BOTTOM])
        cheek_w  = distance(landmarks[_FACE_LEFT],   landmarks[_FACE_RIGHT])
        jaw_w    = distance(landmarks[_JAW_LEFT],     landmarks[_JAW_RIGHT])
        fore_w   = distance(landmarks[_FORE_LEFT],    landmarks[_FORE_RIGHT])

        ratio_hw  = _safe_ratio(face_h, cheek_w)           # height / cheek width
        ratio_jc  = _safe_ratio(jaw_w, cheek_w)            # jaw / cheek
        ratio_fc  = _safe_ratio(fore_w, cheek_w)           # forehead / cheek

        # Heuristic thresholds derived from anthropometric literature
        if ratio_hw < 1.05:
            return "Round"
        if ratio_hw > 1.55:
            return "Oblong"
        if ratio_jc > 0.90 and ratio_hw < 1.25:
            return "Square"
        if ratio_fc > 0.95 and ratio_jc < 0.75:
            return "Heart"
        if fore_w > jaw_w and cheek_w > fore_w and cheek_w > jaw_w:
            return "Diamond"
        return "Oval"

    # ------------------------------------------------------------------ #
    # 3. Eye aspect ratio                                                  #
    # ------------------------------------------------------------------ #

    def get_eye_aspect_ratio(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Average Eye Aspect Ratio (EAR) across both eyes.

        EAR = eye_height / eye_width

        Uses the standard Soukupová & Čech formulation adapted for
        MediaPipe indices.
        """
        r_h = distance(landmarks[_R_EYE_TOP],    landmarks[_R_EYE_BOTTOM])
        r_w = distance(landmarks[_R_EYE_OUTER],  landmarks[_R_EYE_INNER])
        l_h = distance(landmarks[_L_EYE_TOP],    landmarks[_L_EYE_BOTTOM])
        l_w = distance(landmarks[_L_EYE_OUTER],  landmarks[_L_EYE_INNER])

        r_ear = _safe_ratio(r_h, r_w)
        l_ear = _safe_ratio(l_h, l_w)
        return (r_ear + l_ear) / 2.0

    # ------------------------------------------------------------------ #
    # 4. Eye size classification                                           #
    # ------------------------------------------------------------------ #

    def classify_eye_size(self, landmarks: list[tuple[int, int]]) -> str:
        """
        Classify eye openness / size from EAR.

        Returns one of: Closed, Small, Medium, Large
        """
        ear = self.get_eye_aspect_ratio(landmarks)
        if ear < 0.15:
            return "Closed"
        if ear < 0.25:
            return "Small"
        if ear < 0.35:
            return "Medium"
        return "Large"

    # ------------------------------------------------------------------ #
    # 5. Interocular ratio                                                 #
    # ------------------------------------------------------------------ #

    def get_interocular_ratio(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Ratio of interocular distance (inner canthi) to face width.

        Canonical value ≈ 0.33 (one-eye width between eyes).
        """
        inter = distance(landmarks[_R_EYE_INNER], landmarks[_L_EYE_INNER])
        face_w = distance(landmarks[_FACE_LEFT],  landmarks[_FACE_RIGHT])
        return _safe_ratio(inter, face_w)

    # ------------------------------------------------------------------ #
    # 6. Nose length ratio                                                 #
    # ------------------------------------------------------------------ #

    def get_nose_length_ratio(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Ratio of nose length to face height.

        nose_length = distance(nasion, pronasale)
        Canonical value ≈ 0.30.
        """
        nose_len = distance(landmarks[_NOSE_BRIDGE], landmarks[_NOSE_TIP])
        face_h   = distance(landmarks[_FACE_TOP],    landmarks[_FACE_BOTTOM])
        return _safe_ratio(nose_len, face_h)

    # ------------------------------------------------------------------ #
    # 7. Nose width ratio                                                  #
    # ------------------------------------------------------------------ #

    def get_nose_width_ratio(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Ratio of alar (nostril) width to face width.

        Canonical value ≈ 0.25.
        """
        alar_w = distance(landmarks[_NOSE_L_ALAR], landmarks[_NOSE_R_ALAR])
        face_w = distance(landmarks[_FACE_LEFT],   landmarks[_FACE_RIGHT])
        return _safe_ratio(alar_w, face_w)

    # ------------------------------------------------------------------ #
    # 8. Lip thickness ratio                                               #
    # ------------------------------------------------------------------ #

    def get_lip_thickness_ratio(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Ratio of lip height (upper vermillion top → lower vermillion bottom)
        to mouth width (commissure to commissure).

        Higher values → thicker / fuller lips.
        Canonical value ≈ 0.30–0.45.
        """
        lip_h   = distance(landmarks[_UPPER_LIP_TOP],  landmarks[_LOWER_LIP_BOT])
        mouth_w = distance(landmarks[_MOUTH_LEFT],      landmarks[_MOUTH_RIGHT])
        return _safe_ratio(lip_h, mouth_w)

    # ------------------------------------------------------------------ #
    # 9. Symmetry score  (0 – 100, 100 = perfect)                         #
    # ------------------------------------------------------------------ #

    def compute_symmetry_score(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Measure left/right facial symmetry as a percentage score.

        Strategy: mirror each left-side landmark across the vertical face
        midline, compute its distance to the corresponding right-side
        landmark, and normalise by face width.  Score = 100 × (1 − error).

        Landmark pairs selected to cover the main facial regions.
        """
        face_w = distance(landmarks[_FACE_LEFT], landmarks[_FACE_RIGHT])
        if face_w < 1e-6:
            return 0.0

        # (left_index, right_index) symmetric pairs
        pairs: list[tuple[int, int]] = [
            (_L_EYE_OUTER,  _R_EYE_OUTER),
            (_L_EYE_INNER,  _R_EYE_INNER),
            (_L_EYE_TOP,    _R_EYE_TOP),
            (_L_EYE_BOTTOM, _R_EYE_BOTTOM),
            (_NOSE_L_ALAR,  _NOSE_R_ALAR),
            (_MOUTH_LEFT,   _MOUTH_RIGHT),
            (_JAW_LEFT,     _JAW_RIGHT),
            (_FORE_LEFT,    _FORE_RIGHT),
        ]

        # Midline x = average of left and right cheekbone x
        mid_x = (landmarks[_FACE_LEFT][0] + landmarks[_FACE_RIGHT][0]) / 2.0

        pts = np.array(landmarks, dtype=np.float32)

        errors: list[float] = []
        for li, ri in pairs:
            lx, ly = pts[li]
            rx, ry = pts[ri]
            # Mirror left point across midline
            mirrored_x = 2 * mid_x - lx
            err = math.hypot(mirrored_x - rx, ly - ry) / face_w
            errors.append(err)

        mean_error = float(np.mean(errors))
        score = max(0.0, 100.0 * (1.0 - mean_error * 3.0))
        return round(score, 1)

    # ------------------------------------------------------------------ #
    # 10. Golden ratio score  (0 – 100, 100 = ideal φ everywhere)          #
    # ------------------------------------------------------------------ #

    def compute_golden_ratio_score(self, landmarks: list[tuple[int, int]]) -> float:
        """
        Score how closely key facial proportions approach the golden ratio φ.

        Checks several canonical golden-ratio relationships and returns an
        aggregate score 0–100.
        """
        phi = self._PHI

        face_h  = distance(landmarks[_FACE_TOP],     landmarks[_FACE_BOTTOM])
        face_w  = distance(landmarks[_FACE_LEFT],    landmarks[_FACE_RIGHT])
        nose_h  = distance(landmarks[_NOSE_BRIDGE],  landmarks[_NOSE_TIP])
        mouth_w = distance(landmarks[_MOUTH_LEFT],   landmarks[_MOUTH_RIGHT])
        eye_w_r = distance(landmarks[_R_EYE_OUTER],  landmarks[_R_EYE_INNER])
        eye_w_l = distance(landmarks[_L_EYE_OUTER],  landmarks[_L_EYE_INNER])
        inter   = distance(landmarks[_R_EYE_INNER],  landmarks[_L_EYE_INNER])

        # Ratios to compare against φ (or 1/φ)
        ratios: list[tuple[float, float]] = [
            (_safe_ratio(face_h, face_w),         phi),
            (_safe_ratio(face_w, mouth_w),         phi),
            (_safe_ratio(nose_h, face_h),          1.0 / phi),
            (_safe_ratio(inter, (eye_w_r + eye_w_l) / 2.0), phi),
        ]

        scores: list[float] = []
        for actual, target in ratios:
            if target < 1e-6:
                continue
            deviation = abs(actual - target) / target   # fractional deviation
            s = max(0.0, 100.0 * (1.0 - deviation))
            scores.append(s)

        return round(float(np.mean(scores)), 1) if scores else 0.0

    # ------------------------------------------------------------------ #
    # Convenience: compute all metrics at once                             #
    # ------------------------------------------------------------------ #

    def analyze(self, landmarks: list[tuple[int, int]]) -> FaceMetrics:
        """
        Run all analyses and return a populated :class:`FaceMetrics` instance.

        Designed for the main loop — call once per frame.
        """
        return FaceMetrics(
            face_aspect_ratio   = round(self.get_face_aspect_ratio(landmarks),    3),
            face_shape          = self.classify_face_shape(landmarks),
            eye_aspect_ratio    = round(self.get_eye_aspect_ratio(landmarks),     3),
            eye_size            = self.classify_eye_size(landmarks),
            interocular_ratio   = round(self.get_interocular_ratio(landmarks),    3),
            nose_length_ratio   = round(self.get_nose_length_ratio(landmarks),    3),
            nose_width_ratio    = round(self.get_nose_width_ratio(landmarks),     3),
            lip_thickness_ratio = round(self.get_lip_thickness_ratio(landmarks),  3),
            symmetry_score      = self.compute_symmetry_score(landmarks),
            golden_ratio_score  = self.compute_golden_ratio_score(landmarks),
        )
