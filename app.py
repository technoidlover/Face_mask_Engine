"""
app.py

Real-time facial landmark detection demo.

Keyboard controls
-----------------
  q  – quit
  1  – toggle landmark points
  2  – toggle mesh tessellation
  3  – toggle region highlights
  4  – toggle colored mesh
  5  – toggle analysis panel
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from src.detector import FaceDetector
from src.renderer import FaceRenderer
from src.analyzer import FaceAnalyzer


# ─────────────────────────────────────────────────────────────────────── #
# Helpers                                                                  #
# ─────────────────────────────────────────────────────────────────────── #

def _draw_fps(frame: np.ndarray, fps: float) -> None:
    """Render the FPS counter in the top-left corner."""
    label = f"FPS: {fps:.1f}"
    cv2.putText(
        frame,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def _draw_hints(
    frame: np.ndarray,
    show_pts: bool,
    show_mesh: bool,
    show_regions: bool,
    show_colored: bool,
    show_metrics: bool,
) -> None:
    """Render toggle-key hints in the bottom-left corner."""
    h = frame.shape[0]
    hints = [
        f"[1] Points:        {'ON ' if show_pts     else 'OFF'}",
        f"[2] Mesh:          {'ON ' if show_mesh    else 'OFF'}",
        f"[3] Regions:       {'ON ' if show_regions else 'OFF'}",
        f"[4] Colored mesh:  {'ON ' if show_colored else 'OFF'}",
        f"[5] Analysis:      {'ON ' if show_metrics else 'OFF'}",
        "[q] Quit",
    ]
    y_start = h - 10 - len(hints) * 22
    for i, hint in enumerate(hints):
        cv2.putText(
            frame,
            hint,
            (10, y_start + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )


# ─────────────────────────────────────────────────────────────────────── #
# Main application                                                         #
# ─────────────────────────────────────────────────────────────────────── #

def main() -> None:
    """Entry point for the face-mesh demo."""

    # ── Webcam ──────────────────────────────────────────────────────── #
    # On Windows, CAP_DSHOW is more reliable; scan indices 0-4.
    cap: cv2.VideoCapture | None = None
    for _idx in range(5):
        _backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        _cap = cv2.VideoCapture(_idx, _backend)
        if _cap.isOpened():
            cap = _cap
            print(f"[INFO] Webcam opened at device index {_idx}.")
            break
        _cap.release()

    if cap is None:
        print(
            "[ERROR] Could not open any webcam (tried indices 0-4).\n"
            "        Make sure a camera is connected and not used by another app.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Request a reasonably high resolution; camera may silently cap it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ── Core modules ────────────────────────────────────────────────── #
    detector = FaceDetector(model_path="face_landmarker.task")
    renderer = FaceRenderer()
    analyzer = FaceAnalyzer()

    # ── Toggle flags ────────────────────────────────────────────────── #
    show_points:  bool = True
    show_mesh:    bool = True
    show_regions: bool = False
    show_colored: bool = True
    show_metrics: bool = True

    # ── FPS state ───────────────────────────────────────────────────── #
    prev_time: float = time.perf_counter()
    fps: float = 0.0

    print("Face-mesh demo started. Press 'q' to quit.")

    # ── Main loop ───────────────────────────────────────────────────── #
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Dropped frame, skipping.", file=sys.stderr)
            continue

        # Mirror the frame for a more natural selfie view
        frame = cv2.flip(frame, 1)

        # ── Detect ──────────────────────────────────────────────────── #
        landmarks, connections = detector.process(frame)

        # ── Analyse ─────────────────────────────────────────────────── #
        metrics = analyzer.analyze(landmarks) if landmarks else None

        # ── Render overlays ─────────────────────────────────────────── #
        if landmarks:
            if show_mesh:
                renderer.draw_mesh(frame, landmarks, connections)
            if show_colored:
                renderer.draw_colored_mesh(frame, landmarks)
            if show_regions:
                renderer.draw_all_regions(frame, landmarks)
            if show_points:
                renderer.draw_points(frame, landmarks)
            if show_metrics and metrics is not None:
                renderer.draw_metrics(frame, metrics)
        else:
            cv2.putText(
                frame,
                "No face detected",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        # ── FPS ─────────────────────────────────────────────────────── #
        now = time.perf_counter()
        elapsed = now - prev_time
        fps = 1.0 / elapsed if elapsed > 0 else fps
        prev_time = now

        _draw_fps(frame, fps)
        _draw_hints(frame, show_points, show_mesh, show_regions, show_colored, show_metrics)

        # ── Display ─────────────────────────────────────────────────── #
        cv2.imshow("Face Mesh Demo", frame)

        # ── Keyboard ────────────────────────────────────────────────── #
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("1"):
            show_points = not show_points
            print(f"[toggle] Points  -> {'ON' if show_points  else 'OFF'}")
        elif key == ord("2"):
            show_mesh = not show_mesh
            print(f"[toggle] Mesh    -> {'ON' if show_mesh    else 'OFF'}")
        elif key == ord("3"):
            show_regions = not show_regions
            print(f"[toggle] Regions      -> {'ON' if show_regions else 'OFF'}")
        elif key == ord("4"):
            show_colored = not show_colored
            print(f"[toggle] Colored mesh -> {'ON' if show_colored else 'OFF'}")
        elif key == ord("5"):
            show_metrics = not show_metrics
            print(f"[toggle] Analysis     -> {'ON' if show_metrics else 'OFF'}")

    # ── Cleanup ─────────────────────────────────────────────────────── #
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Demo closed.")


if __name__ == "__main__":
    main()
