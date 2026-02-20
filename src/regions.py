"""
regions.py

Defines facial landmark index sets for key face regions using
MediaPipe FaceMesh topology (468 base points + 10 iris refinement points).

Index sets are used both for the legacy filled-region renderer and for the
new structured colored-mesh renderer.
"""

from __future__ import annotations


# ──────────────────────────────────────────────────────────────────────── #
# Contour index lists (ordered — used as polylines / filled polys)        #
# ──────────────────────────────────────────────────────────────────────── #

# Left eye contour (viewer's right)
LEFT_EYE: list[int] = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
]

# Right eye contour (viewer's left)
RIGHT_EYE: list[int] = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
]

# Left eyebrow
LEFT_EYEBROW: list[int] = [
    336, 296, 334, 293, 300,
    276, 283, 282, 295, 285,
]

# Right eyebrow
RIGHT_EYEBROW: list[int] = [
    70, 63, 105, 66, 107,
    55, 65, 52, 53, 46,
]

# Nose bridge + alar contour
NOSE: list[int] = [
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
    98, 97, 326, 327, 294, 278, 279, 360, 363,
    440, 275, 45, 220, 115, 48, 64, 98,
]

# Outer lip boundary (upper + lower vermillion)
LIPS_OUTER: list[int] = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]

# Inner lip boundary
LIPS_INNER: list[int] = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]

# Legacy combined mouth (kept for REGIONS mapping)
MOUTH: list[int] = LIPS_OUTER + LIPS_INNER

# Face oval / jawline
FACE_OVAL: list[int] = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109,
]

# Iris landmarks (requires refine_landmarks=True — indices 468-477)
# Right iris: center=468, boundary=469-472
# Left  iris: center=473, boundary=474-477
IRIS_RIGHT: list[int] = [469, 470, 471, 472]
IRIS_LEFT:  list[int] = [474, 475, 476, 477]


# ──────────────────────────────────────────────────────────────────────── #
# Color palette — BGR                                                      #
# ──────────────────────────────────────────────────────────────────────── #

class MeshColors:
    """Named BGR color constants for the structured mesh renderer."""
    FACE_SKIN:   tuple[int, int, int] = (200, 255, 255)  # light cyan
    CONTOUR:     tuple[int, int, int] = (0,   255,   0)  # green
    EYE:         tuple[int, int, int] = (255, 100,   0)  # blue-orange
    EYEBROW:     tuple[int, int, int] = (0,   255, 255)  # yellow
    NOSE:        tuple[int, int, int] = (255, 255,   0)  # cyan
    LIPS_OUTER:  tuple[int, int, int] = (255,   0, 255)  # magenta
    LIPS_INNER:  tuple[int, int, int] = (0,     0, 255)  # red
    IRIS:        tuple[int, int, int] = (255,   0, 200)  # purple


# ──────────────────────────────────────────────────────────────────────── #
# Helper — convert ordered index list → closed-loop edge pairs            #
# ──────────────────────────────────────────────────────────────────────── #

def _to_pairs(indices: list[int]) -> list[tuple[int, int]]:
    """
    Convert a list of landmark indices into sequential closed-loop edge pairs.

    Example: [a, b, c] → [(a,b), (b,c), (c,a)]
    """
    n = len(indices)
    return [(indices[i], indices[(i + 1) % n]) for i in range(n)]


# ──────────────────────────────────────────────────────────────────────── #
# Structured mesh topology                                                 #
# name → (edge_pairs, color_BGR, line_thickness)                          #
# ──────────────────────────────────────────────────────────────────────── #

MESH_TOPOLOGY: dict[str, tuple[list[tuple[int, int]], tuple[int, int, int], int]] = {
    "FACE_CONTOUR":  (_to_pairs(FACE_OVAL),    MeshColors.CONTOUR,    2),
    "LEFT_EYE":      (_to_pairs(LEFT_EYE),     MeshColors.EYE,        1),
    "RIGHT_EYE":     (_to_pairs(RIGHT_EYE),    MeshColors.EYE,        1),
    "LEFT_EYEBROW":  (_to_pairs(LEFT_EYEBROW), MeshColors.EYEBROW,    1),
    "RIGHT_EYEBROW": (_to_pairs(RIGHT_EYEBROW),MeshColors.EYEBROW,    1),
    "NOSE":          (_to_pairs(NOSE),         MeshColors.NOSE,       1),
    "LIPS_OUTER":    (_to_pairs(LIPS_OUTER),   MeshColors.LIPS_OUTER, 2),
    "LIPS_INNER":    (_to_pairs(LIPS_INNER),   MeshColors.LIPS_INNER, 1),
    "IRIS_LEFT":     (_to_pairs(IRIS_LEFT),    MeshColors.IRIS,       2),
    "IRIS_RIGHT":    (_to_pairs(IRIS_RIGHT),   MeshColors.IRIS,       2),
}


# ──────────────────────────────────────────────────────────────────────── #
# Legacy filled-region mapping (used by draw_all_regions)                 #
# ──────────────────────────────────────────────────────────────────────── #

# Legacy colour map (BGR)
REGION_COLORS: dict[str, tuple[int, int, int]] = {
    "LEFT_EYE":      (0, 255, 200),
    "RIGHT_EYE":     (0, 255, 200),
    "LEFT_EYEBROW":  (0, 200, 255),
    "RIGHT_EYEBROW": (0, 200, 255),
    "NOSE":          (255, 180, 0),
    "MOUTH":         (0, 80, 255),
    "FACE_OVAL":     (180, 255, 0),
}

# name -> (indices, color)
REGIONS: dict[str, tuple[list[int], tuple[int, int, int]]] = {
    "LEFT_EYE":      (LEFT_EYE,      REGION_COLORS["LEFT_EYE"]),
    "RIGHT_EYE":     (RIGHT_EYE,     REGION_COLORS["RIGHT_EYE"]),
    "LEFT_EYEBROW":  (LEFT_EYEBROW,  REGION_COLORS["LEFT_EYEBROW"]),
    "RIGHT_EYEBROW": (RIGHT_EYEBROW, REGION_COLORS["RIGHT_EYEBROW"]),
    "NOSE":          (NOSE,          REGION_COLORS["NOSE"]),
    "MOUTH":         (MOUTH,         REGION_COLORS["MOUTH"]),
    "FACE_OVAL":     (FACE_OVAL,     REGION_COLORS["FACE_OVAL"]),
}
