# Face Mesh Demo — Nhận Diện Khuôn Mặt Thời Gian Thực

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/MediaPipe-0.9%E2%80%930.10-green?logo=google" />
  <img src="https://img.shields.io/badge/OpenCV-4.8%2B-red?logo=opencv" />
  <img src="https://img.shields.io/badge/Platform-Windows-lightgrey?logo=windows" />
</p>

---

## 🇻🇳 Tiếng Việt

### Giới thiệu

Ứng dụng nhận dạng và hiển thị lưới điểm mốc khuôn mặt (**468 điểm**) theo thời gian thực từ webcam, sử dụng **MediaPipe Face Landmarker Task API** và **OpenCV**.

Ngoài việc hiển thị lưới mặt, ứng dụng còn tích hợp **bộ phân tích hình học khuôn mặt** với 10 chỉ số như tỷ lệ vàng, độ đối xứng, hình dạng khuôn mặt, v.v.

---

### Cấu trúc dự án

```
facedetect1/
├── app.py                  # Vòng lặp chính — webcam, phát hiện, hiển thị
├── face_landmarker.task    # Model MediaPipe (tải về riêng)
├── requirements.txt        # Các thư viện cần cài
└── src/
    ├── __init__.py
    ├── detector.py         # Phát hiện điểm mốc (MediaPipe Task API)
    ├── renderer.py         # Vẽ lưới, vùng màu, bảng phân tích
    ├── analyzer.py         # Phân tích hình học khuôn mặt (10 chỉ số)
    ├── regions.py          # Màu sắc và định nghĩa vùng khuôn mặt
    └── mesh_topology.py    # Toàn bộ 468 cạnh tam giác chính thức MediaPipe
```

---

### Yêu cầu hệ thống

| Thành phần | Phiên bản |
|-----------|-----------|
| Python | 3.9 trở lên |
| opencv-python | ≥ 4.8.0 |
| mediapipe | ≥ 0.9.0, < 0.11.0 |
| numpy | ≥ 1.24.0 |
| Webcam | Bất kỳ camera USB hoặc tích hợp |

---

### Cài đặt

**1. Clone hoặc tải dự án:**

```bash
git clone <url-repo>
cd facedetect1
```

**2. Tạo môi trường ảo (khuyến nghị):**

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# hoặc: source .venv/bin/activate  (Linux/macOS)
```

**3. Cài thư viện:**

```bash
pip install -r requirements.txt
```

**4. Tải model MediaPipe:**

Tải file `face_landmarker.task` từ trang chính thức MediaPipe và đặt vào thư mục gốc của dự án:

```
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

---

### Chạy ứng dụng

```bash
python app.py
```

Ứng dụng sẽ tự động quét các thiết bị webcam từ chỉ số 0 đến 4 (backend Windows `CAP_DSHOW`).

---

### Phím tắt

| Phím | Chức năng |
|------|-----------|
| `1` | Bật/tắt hiển thị điểm mốc |
| `2` | Bật/tắt lưới tam giác thô |
| `3` | Bật/tắt vùng màu theo vùng khuôn mặt |
| `4` | Bật/tắt lưới màu có cấu trúc (mặc định: **BẬT**) |
| `5` | Bật/tắt bảng phân tích hình học (mặc định: **BẬT**) |
| `q` | Thoát |

---

### Bảng phân tích hình học

Khi bảng phân tích được bật (`5`), ứng dụng tính toán và hiển thị 10 chỉ số:

| Chỉ số | Mô tả |
|--------|-------|
| Tỷ lệ khuôn mặt | Chiều rộng / chiều cao khuôn mặt |
| Hình dạng khuôn mặt | Oval, tròn, vuông, trái tim, v.v. |
| Tỷ lệ mắt (trái/phải) | Độ mở của mắt |
| Kích thước mắt | Nhỏ, trung bình, lớn |
| Tỷ lệ mắt cách nhau | So với chiều rộng khuôn mặt |
| Tỷ lệ mũi (dài/rộng) | Kích thước mũi tương đối |
| Tỷ lệ môi | Độ dày môi |
| Điểm đối xứng | 0–100, 100 = hoàn toàn đối xứng |
| Điểm tỷ lệ vàng | Độ gần với tỷ lệ φ ≈ 1.618 |

---

### Lưới màu có cấu trúc

Lưới màu sử dụng hơn **~950 cạnh tam giác** chính thức từ MediaPipe, chia theo vùng:

- 🔵 **Viền khuôn mặt** (face oval)
- 🟢 **Mắt** (trái & phải)
- 🟡 **Lông mày** (trái & phải)
- 🔴 **Môi**
- 🔵 **Mống mắt / iris** (yêu cầu `refine_landmarks=True`)
- ⬜ **Lưới nền** (toàn bộ tessellation màu xanh nhạt)

---

## 🇬🇧 English

### Overview

A real-time face mesh demo that detects and renders **468 facial landmarks** from a webcam feed using the **MediaPipe Face Landmarker Task API** (v0.10+) and **OpenCV**.

In addition to mesh rendering, the app includes a **face geometry analysis engine** computing 10 geometric metrics such as the golden ratio score, symmetry score, face shape classification, and per-feature proportions.

---

### Project Structure

```
facedetect1/
├── app.py                  # Main loop — webcam capture, detection, rendering
├── face_landmarker.task    # MediaPipe model file (download separately)
├── requirements.txt        # Python dependencies
└── src/
    ├── __init__.py
    ├── detector.py         # Landmark detection (MediaPipe Task API)
    ├── renderer.py         # Mesh, contour, region, and analysis panel drawing
    ├── analyzer.py         # Face geometry analysis (10 metrics)
    ├── regions.py          # Region colour definitions and legacy landmark sets
    └── mesh_topology.py    # Official MediaPipe 468-landmark tessellation edges
```

---

### Requirements

| Component | Version |
|-----------|---------|
| Python | 3.9 or later |
| opencv-python | ≥ 4.8.0 |
| mediapipe | ≥ 0.9.0, < 0.11.0 |
| numpy | ≥ 1.24.0 |
| Webcam | Any USB or built-in camera |

---

### Installation

**1. Clone or download the project:**

```bash
git clone <repo-url>
cd facedetect1
```

**2. Create a virtual environment (recommended):**

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# or: source .venv/bin/activate  (Linux/macOS)
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Download the MediaPipe model:**

Download `face_landmarker.task` from the official MediaPipe model page and place it in the project root:

```
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

---

### Running the App

```bash
python app.py
```

On Windows, the app automatically scans webcam device indices 0–4 using the `CAP_DSHOW` backend.

---

### Keyboard Controls

| Key | Action |
|-----|--------|
| `1` | Toggle landmark points |
| `2` | Toggle raw triangular mesh |
| `3` | Toggle filled region highlights |
| `4` | Toggle structured colored mesh (default: **ON**) |
| `5` | Toggle geometry analysis panel (default: **ON**) |
| `q` | Quit |

---

### Geometry Analysis Panel

When enabled (key `5`), the overlay panel shows 10 real-time metrics:

| Metric | Description |
|--------|-------------|
| Face Aspect Ratio | Width-to-height ratio of the face bounding box |
| Face Shape | Oval / Round / Square / Heart / Oblong classification |
| Eye Aspect Ratio (L/R) | Openness ratio for each eye |
| Eye Size | Small / Medium / Large classification |
| Interocular Ratio | Eye spacing relative to face width |
| Nose Length Ratio | Nose length relative to face height |
| Nose Width Ratio | Nose width relative to face width |
| Lip Thickness Ratio | Vertical lip thickness relative to face height |
| Symmetry Score | 0–100, where 100 = perfect bilateral symmetry |
| Golden Ratio Score | Proximity to φ ≈ 1.618 across facial proportions |

---

### Structured Colored Mesh

The colored mesh uses **~950 official triangular tessellation edges** from MediaPipe, rendered in layered order:

| Layer | Color | Region |
|-------|-------|--------|
| Base tessellation | Light cyan | Full face triangles |
| Face oval | Lime | Outer face contour |
| Eyes | Cyan | Left and right eye outlines |
| Eyebrows | Yellow | Left and right eyebrows |
| Lips | Red-orange | Outer + inner lip contours |
| Irises | Cyan | Iris rings (requires `refine_landmarks=True`) |

---

### Architecture

```
app.py
  └─ FaceDetector.process(frame)
       └─ MediaPipe FaceLandmarker.detect_for_video()
            └─ returns (landmarks: list[(x,y)], connections: FACEMESH_TESSELLATION)
  └─ FaceAnalyzer.analyze(landmarks)
       └─ returns FaceMetrics dataclass (10 scores)
  └─ FaceRenderer
       ├─ draw_mesh()          — raw tessellation lines
       ├─ draw_colored_mesh()  — tessellation + coloured region contours
       ├─ draw_all_regions()   — filled polygon regions (legacy)
       ├─ draw_points()        — landmark dots
       └─ draw_metrics()       — semi-transparent analysis overlay
```

---

### Troubleshooting

| Problem | Solution |
|---------|----------|
| `Cannot open webcam` | Make sure a camera is connected; try changing device index in `app.py` |
| `module 'mediapipe' has no attribute 'solutions'` | Downgrade: `pip install "mediapipe>=0.9.0,<0.11.0"` |
| Low FPS | Reduce frame resolution or disable the analysis panel (`5`) |
| `face_landmarker.task` not found | Download the model file and place it in the project root |
| Black screen / frozen | Restart the app; check if another app is using the webcam |

---

### License

This project is for educational and demonstration purposes.  
MediaPipe is developed by Google and licensed under the [Apache 2.0 License](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE).
