from __future__ import annotations

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class FaceDetector:
    """
    Face detector using MediaPipe 0.10+ Task API.
    """

    def __init__(self, model_path: str = "face_landmarker.task") -> None:
        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self.detector = vision.FaceLandmarker.create_from_options(options)

    def process(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
        result = self.detector.detect_for_video(mp_image, timestamp)

        if not result.face_landmarks:
            return [], []

        h, w, _ = frame.shape
        landmarks = []

        # for lm in result.face_landmarks[0]:
        #     x = int(lm.x * w)
        #     y = int(lm.y * h)
        #     landmarks.append((x, y))
        face_landmarks = result.face_landmarks[0]

        landmarks = []
        for lm in face_landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            landmarks.append((x, y))

        # Instead of mp.solutions, we return simple sequential connections
        connections = [(i, i + 1) for i in range(len(landmarks) - 1)]

        return landmarks, connections

    def close(self) -> None:
        self.detector.close()