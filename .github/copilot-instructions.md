# Project Overview

This project is a real-time facial landmark detection demo built with Python.

The goal is to:

- Capture webcam video using OpenCV
- Detect face using MediaPipe Face Mesh
- Extract 468 facial landmarks
- Draw:
  - Individual landmark points
  - Full face mesh connections
  - Highlight facial regions (eyes, eyebrows, nose, mouth, jawline)
- Display FPS counter
- Support keyboard toggles

This is a foundation for a future physiognomy (face analysis) system.

---

# Technical Stack

- Python 3.10+
- OpenCV
- MediaPipe
- NumPy

---

# Architecture Requirements

The project MUST follow this structure:

face-demo/
│
├── app.py
├── requirements.txt
├── src/
│   ├── detector.py
│   ├── renderer.py
│   └── regions.py

Use modular clean OOP architecture.

---

# Responsibilities

## detector.py

Create class `FaceDetector`:

- Initialize MediaPipe FaceMesh with:
    static_image_mode=False
    max_num_faces=1
    refine_landmarks=True
    min_detection_confidence=0.5
    min_tracking_confidence=0.5

- Method:
    process(frame: np.ndarray) -> tuple[list, any]

Returns:
- landmarks as pixel coordinates
- mesh connections

Must convert normalized landmark coordinates to pixel coordinates.

---

## regions.py

Define facial landmark index sets for:

- LEFT_EYE
- RIGHT_EYE
- LEFT_EYEBROW
- RIGHT_EYEBROW
- NOSE
- MOUTH
- FACE_OVAL

Use MediaPipe face mesh landmark indices.

Store as Python sets or lists of integers.

---

## renderer.py

Create class `FaceRenderer`:

Methods:

- draw_points(frame, landmarks)
- draw_mesh(frame, landmarks, connections)
- draw_region(frame, landmarks, region_indices, color)
- draw_all_regions(frame, landmarks)

Use cv2.circle for points.
Use cv2.line for mesh.
Use cv2.polylines or fillPoly for regions.

---

## app.py

Main application loop:

- Initialize webcam
- Instantiate FaceDetector
- Instantiate FaceRenderer
- Loop:
    - Read frame
    - Process face
    - Draw overlays based on toggle flags
    - Show FPS
    - Handle keyboard input

Keyboard controls:
    q → quit
    1 → toggle points
    2 → toggle mesh
    3 → toggle region highlights

Display FPS in top-left corner.

---

# Coding Standards

- Use type hints
- Use docstrings
- No global state
- Clean, readable code
- Realtime optimized
- Handle no-face case gracefully

---

# Performance Requirements

- Must run realtime on webcam
- Avoid heavy recalculations inside loop
- Use efficient drawing

---

# Deliverables

Copilot must generate:

- All source files
- Complete working demo
- requirements.txt
- Proper imports
- Clear class separation