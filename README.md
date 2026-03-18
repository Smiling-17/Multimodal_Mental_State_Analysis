# LetMe - Visual + Voice Mental-State Scoring

> **VN:** Dự án nghiên cứu/personal portfolio để phân tích tín hiệu từ khuôn mặt và giọng nói, sau đó tổng hợp thành điểm cuối cùng.  
> **EN:** A research/personal portfolio project that analyzes facial and vocal signals, then combines them into a final score.

---

## Demo Nhanh | Quick Demo
### Real-time Face Recognition
> Watch how the system detects and recognizes faces in real-time with anti-spoofing protection.

![Real-time Detection](assets/demo_import_video.mp4)

### User Enrollment Process
> See the 3-step enrollment process: straight face → left turn → right turn

![Enrollment Demo](assets/demo_webcam.mp4)

<<<<<<< HEAD
![Import-mode demo](assets/demo_import_video.gif)

[Open full import-mode video](assets/demo_import_video.mp4)

  </td>
    <td width="50%" valign="top">

**Webcam Mode**

The user records directly from the camera and microphone, then the pipeline continues to analysis.

![Webcam-mode demo](assets/demo_webcam.gif)

[Open full webcam-mode video](assets/demo_webcam.mp4)

  </td>
  </tr>
</table>

> **Note:** The GIF previews should render directly in GitHub README. Use the MP4 links above for the full-resolution videos.
=======
>>>>>>> 78c92a1fba7549c8832ff0ba286d3e04bd882b64

---

## Mục lục | Table of Contents

- [Tiếng Việt](#tiếng-việt)
- [English](#english)

---

## Tiếng Việt

### 1) Giới thiệu

**LetMe** là pipeline AI đa mô-đun gồm:
- **Visual branch**: phân tích video khuôn mặt (emotion, smile, eye status, skin status, head pose).
- **Voice branch**: phân tích audio (emotion + đặc trưng giọng nói như pitch/intensity/speech-rate).
- **Fusion step**: hợp nhất kết quả Visual + Voice thành điểm tổng hợp.

Mục tiêu của repo là:
- Minh họa thiết kế pipeline đa luồng.
- Thể hiện cách tổ chức mô-đun ML/CV/Audio trong một project Python.
- Dùng làm portfolio kỹ thuật (không phải sản phẩm y tế).

> **Lưu ý quan trọng:** Dự án **không dùng để chẩn đoán y khoa**. Kết quả chỉ mang tính tham khảo kỹ thuật/nghiên cứu.

---

### 2) Kiến trúc tổng quan

Entrypoint chính: `python -m main`

```mermaid
flowchart TD
    A["Start: python -m main"] --> B{"Chọn input mode"}
    B -->|"1: Webcam + Mic"| C["core.webcam<br/>Ghi video + audio mới"]
    B -->|"2: Import video"| D["Kiểm tra đúng 1 video<br/>Extract audio bằng FFmpeg"]
    C --> E["Chạy song song"]
    D --> E
    E --> F["core.visual<br/>Phân tích frame khuôn mặt"]
    E --> G["core.voice<br/>Phân tích audio"]
    F --> H["score_frame_visual.csv"]
    G --> I["score_voice.csv"]
    H --> J["core.utils.calculator_total_score"]
    I --> J
    J --> K["Ghi cột Score_voice_visual + In điểm cuối"]
```

---

### 3) Cấu trúc thư mục

```text
Letme/
├─ main.py                           # Orchestrator pipeline
├─ configs/
│  └─ config.yaml                    # Đường dẫn, trọng số, tham số runtime
├─ core/
│  ├─ webcam.py                      # Script ghi webcam + mic
│  ├─ visual.py                      # Script phân tích visual
│  ├─ voice.py                       # Script phân tích voice
│  ├─ utils.py                       # Utility + merge score
│  ├─ emotion_detection.py           # DeepFace emotion
│  ├─ face_detection.py              # YOLO face detection
│  ├─ face_landmarker_task.py        # MediaPipe face landmarks
│  ├─ headpose.py                    # Head pose estimation
│  ├─ eyestatus.py                   # Eye status scoring
│  ├─ skinstatus.py                  # Dark-circle scoring
│  └─ smiling.py                     # Smile scoring
├─ models/                           # Model files (được commit trong repo)
├─ data/
│  ├─ input/
│  │  ├─ video/                      # Input video runtime
│  │  └─ audio/                      # Input audio runtime
│  └─ output/
│     ├─ frame_video/                # Frame trích xuất từ visual
│     ├─ chart_feature_audio/        # Chart voice features
│     ├─ score_frame_visual.csv      # Visual scores
│     └─ score_voice.csv             # Voice scores
└─ assets/
   ├─ demo_import_video.mp4          # Import-mode demo video
   └─ demo_webcam.mp4                # Webcam-mode demo video
```

---

### 4) Công nghệ chính

- Python, NumPy, Pandas
- OpenCV, MediaPipe, Ultralytics YOLO, DeepFace
- Parselmouth, Transformers (Hugging Face), Matplotlib
- FFmpeg / ffprobe

---

### 5) Điều kiện chạy (Prerequisites)

- Python **3.11.x** khuyến nghị để tương thích dependency ML/CV ổn định.
- FFmpeg đã cài và có trong PATH (`ffmpeg -version` chạy được).
- Camera + Microphone (nếu chạy mode webcam).
- Internet cho lần tải model Hugging Face đầu tiên trong nhánh voice.
- Tùy chọn: đặt `HF_TOKEN` để tải nhanh/stable hơn.

PowerShell:
```powershell
setx HF_TOKEN "your_token_here"
```

---

### 6) Cài đặt môi trường

#### Cách A - Conda (khuyến nghị trên Windows)

```bash
conda env create -f environment.yml
conda activate letme
pip install -r requirements.txt
```

#### Cách B - venv + pip

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

### 7) Cách chạy nhanh (Quickstart)

1. Chuẩn bị input:
- **Mode import (`2`)**: đặt **đúng 1 video** trong `data/input/video`.
- **Mode webcam (`1`)**: hệ thống tự tạo video/audio mới.

2. Chạy pipeline:
```bash
python -m main
```

3. Chọn mode:
- `1`: Webcam + Mic
- `2`: Import video có sẵn

4. Kết quả đầu ra:
- `data/output/score_frame_visual.csv`
- `data/output/score_voice.csv`
- Log terminal hiển thị điểm tổng hợp cuối cùng.

---

### 8) Ý nghĩa file output

#### `data/output/score_frame_visual.csv`

- `Frame`: tên frame (`frame_0`, `frame_1`, ..., `Final Score`)
- `Score`: điểm visual theo từng frame (thang 0 -> 1)
- `Score_voice_visual`: điểm sau khi hợp nhất với voice

#### `data/output/score_voice.csv`

- `Final_score`: điểm voice tổng hợp
- `Score_features`: điểm từ đặc trưng âm học
- `Score_emotion`: điểm từ cảm xúc giọng nói

#### Công thức fusion hiện tại

```text
Score_voice_visual = Score * 0.7 + Final_score_voice * 0.3
```

---

### 9) Cấu hình quan trọng (`configs/config.yaml`)

Các nhóm cấu hình chính:
- `path`: input/output folders và file score.
- `webcam`: duration, fps, resolution, sample-rate, audio filename.
- `visual`: trọng số nhánh visual và các thành phần con.
- `visual.frame_sample_interval_sec`: tần suất trích frame (giây/frame mẫu).
- `visual.top_k_frames`: số frame điểm cao dùng để tính `Final Score` visual.
- `voice`: trọng số nhánh voice + ngưỡng normal range.
- `questions`: danh sách câu hỏi hiển thị khi quay webcam.

> Bạn có thể thay đổi trọng số hoặc đường dẫn trong `config.yaml` mà không cần sửa logic trong `core`.

---

### 10) Demo

- Import video demo: [assets/demo_import_video.mp4](assets/demo_import_video.mp4)
- Webcam demo: [assets/demo_webcam.mp4](assets/demo_webcam.mp4)

---

### 11) Troubleshooting

**1) `No module named 'core'`**
- Chạy bằng entrypoint chuẩn:
```bash
python -m main
```
- Không chạy trực tiếp `python core/visual.py` trong ngữ cảnh sai path.

**2) Lỗi “Có nhiều hơn 1 video” hoặc “nhiều hơn 1 audio”**
- Đảm bảo input folder chỉ có đúng 1 file hợp lệ trước khi chạy mode import.

**3) Visual score quá thấp / bằng 0**
- Video có thể thiếu khuôn mặt rõ ràng hoặc ánh sáng kém.
- Kiểm tra camera angle, độ sáng, khoảng cách.

**4) Voice chạy chậm ở lần đầu**
- Do tải model từ Hugging Face.
- Thiết lập `HF_TOKEN` để ổn định tốc độ tải.

**5) FFmpeg lỗi không tìm thấy**
- Cài FFmpeg và thêm vào PATH, kiểm tra bằng:
```bash
ffmpeg -version
```

---

### 12) Giới hạn hiện tại

- Dự án tập trung vào mục tiêu portfolio/research, chưa tối ưu production.
- Hiệu năng phụ thuộc mạnh vào chất lượng input và phần cứng.
- Chưa có benchmark khoa học trên dataset lâm sàng chuẩn.

---

### 13) Roadmap gợi ý

- Tách rõ lớp library logic và script entrypoint.
- Thêm test tự động + CI.
- Thêm báo cáo trực quan tổng hợp (HTML/PDF dashboard).
- Đóng gói CLI chuẩn cho nhiều mode chạy.

---

## English

### 1) Overview

**LetMe** is a multi-module AI pipeline with:
- **Visual branch**: facial video analysis (emotion, smile, eye status, skin status, head pose).
- **Voice branch**: audio analysis (speech emotion + acoustic features such as pitch/intensity/speech rate).
- **Fusion step**: combines Visual and Voice scores into a final score.

Project goals:
- Demonstrate a practical multi-threaded ML pipeline.
- Showcase modular organization for CV + audio processing in Python.
- Serve as a technical portfolio project (not a medical product).

> **Important:** This repository is **not** a medical diagnostic system.

---

### 2) System Architecture

Main entrypoint: `python -m main`

Runtime flow:
1. Choose input mode:
- `1`: Webcam + Mic (record fresh video/audio)
- `2`: Import an existing video
2. Run in parallel:
- `core.visual`
- `core.voice`
3. Merge scores:
- `core.utils.calculator_total_score(...)`
- Write `Score_voice_visual` column
- Print final fused score in terminal

---

### 3) Project Structure

```text
Letme/
├─ main.py                           # Pipeline orchestrator
├─ configs/config.yaml               # Paths, weights, runtime settings
├─ core/                             # Main processing modules
├─ models/                           # Model files (committed in repo)
├─ data/input/                       # Runtime inputs
├─ data/output/                      # Runtime outputs
└─ assets/                           # Portfolio demo videos
```

---

### 4) Tech Stack

- Python, NumPy, Pandas
- OpenCV, MediaPipe, Ultralytics YOLO, DeepFace
- Parselmouth, Transformers (Hugging Face), Matplotlib
- FFmpeg / ffprobe

---

### 5) Prerequisites

- Recommended Python version: **3.11.x**
- FFmpeg available in PATH (`ffmpeg -version`)
- Camera + microphone (for webcam mode)
- Internet access for first-time Hugging Face model download
- Optional: `HF_TOKEN` for better HF download rate limits

PowerShell:
```powershell
setx HF_TOKEN "your_token_here"
```

---

### 6) Environment Setup

#### Option A - Conda (recommended on Windows)

```bash
conda env create -f environment.yml
conda activate letme
pip install -r requirements.txt
```

#### Option B - venv + pip

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

### 7) Quickstart

1. Prepare input:
- **Import mode (`2`)**: keep **exactly one video file** in `data/input/video`.
- **Webcam mode (`1`)**: the system records fresh video/audio files.

2. Run:
```bash
python -m main
```

3. Choose mode in prompt:
- `1` Webcam + Mic
- `2` Import existing video

4. Check outputs:
- `data/output/score_frame_visual.csv`
- `data/output/score_voice.csv`
- Terminal log includes the final fused score.

---

### 8) Output Schema

#### `data/output/score_frame_visual.csv`

- `Frame`: frame id (`frame_0`, `frame_1`, ..., `Final Score`)
- `Score`: per-frame visual score (0 -> 1)
- `Score_voice_visual`: fused score with voice

#### `data/output/score_voice.csv`

- `Final_score`: total voice score
- `Score_features`: acoustic feature score
- `Score_emotion`: speech emotion score

#### Current fusion formula

```text
Score_voice_visual = Score * 0.7 + Final_score_voice * 0.3
```

---

### 9) Configuration (`configs/config.yaml`)

Key config blocks:
- `path`: input/output folders and score files
- `webcam`: duration, FPS, resolution, sample rate, output names
- `visual`: visual branch weights
- `visual.frame_sample_interval_sec`: frame sampling interval in seconds
- `visual.top_k_frames`: number of highest-scoring frames used for visual final score
- `voice`: voice branch weights and normal ranges
- `questions`: on-screen prompts for webcam mode

You can tune these values without changing core logic.

---

### 10) Demo Assets

- Import-mode demo video: [assets/demo_import_video.mp4](assets/demo_import_video.mp4)
- Webcam-mode demo video: [assets/demo_webcam.mp4](assets/demo_webcam.mp4)

---

### 11) Troubleshooting

**1) `No module named 'core'`**
- Use the official entrypoint:
```bash
python -m main
```

**2) “More than one video/audio file” validation error**
- Keep exactly one valid input file in the relevant input folder.

**3) Very low or zero visual score**
- Face may not be reliably detected due to lighting/pose/quality.

**4) Slow first-time voice run**
- Hugging Face model download happens on first run.
- Set `HF_TOKEN` for better reliability.

**5) FFmpeg not found**
- Install FFmpeg and ensure it is in PATH.

---

### 12) Current Limitations

- This is a portfolio/research-oriented project, not production-grade medical software.
- Performance depends on hardware and input quality.
- No clinical-grade benchmarking included.

---

### 13) Suggested Next Steps

- Add automated tests and CI.
- Separate reusable library code from script entrypoints.
- Add dashboard/report generation for final outputs.
- Provide a dedicated CLI interface for cleaner UX.
