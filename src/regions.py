"""
regions.py

Defines facial landmark index sets for key face regions using
MediaPipe FaceMesh 468-point topology.
"""

# Left eye contour indices
LEFT_EYE: list[int] = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
]

# Right eye contour indices
RIGHT_EYE: list[int] = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
]

# Left eyebrow indices
LEFT_EYEBROW: list[int] = [
    336, 296, 334, 293, 300,
    276, 283, 282, 295, 285,
]

# Right eyebrow indices
RIGHT_EYEBROW: list[int] = [
    70, 63, 105, 66, 107,
    55, 65, 52, 53, 46,
]

# Nose bridge + tip indices
NOSE: list[int] = [
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
    98, 97, 2, 326, 327, 294, 278, 279, 360, 363,
    440, 275, 4, 45, 220, 115, 48, 64, 98,
]

# Mouth / lips contour indices
MOUTH: list[int] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
    95, 78, 191, 80, 81, 82,
]

# Face oval / jawline indices
FACE_OVAL: list[int] = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109,
]

# Region color map (BGR)
REGION_COLORS: dict[str, tuple[int, int, int]] = {
    "LEFT_EYE":      (0, 255, 200),
    "RIGHT_EYE":     (0, 255, 200),
    "LEFT_EYEBROW":  (0, 200, 255),
    "RIGHT_EYEBROW": (0, 200, 255),
    "NOSE":          (255, 180, 0),
    "MOUTH":         (0, 80, 255),
    "FACE_OVAL":     (180, 255, 0),
}

# Consolidated mapping: name -> (indices, color)
REGIONS: dict[str, tuple[list[int], tuple[int, int, int]]] = {
    "LEFT_EYE":      (LEFT_EYE,      REGION_COLORS["LEFT_EYE"]),
    "RIGHT_EYE":     (RIGHT_EYE,     REGION_COLORS["RIGHT_EYE"]),
    "LEFT_EYEBROW":  (LEFT_EYEBROW,  REGION_COLORS["LEFT_EYEBROW"]),
    "RIGHT_EYEBROW": (RIGHT_EYEBROW, REGION_COLORS["RIGHT_EYEBROW"]),
    "NOSE":          (NOSE,          REGION_COLORS["NOSE"]),
    "MOUTH":         (MOUTH,         REGION_COLORS["MOUTH"]),
    "FACE_OVAL":     (FACE_OVAL,     REGION_COLORS["FACE_OVAL"]),
}
