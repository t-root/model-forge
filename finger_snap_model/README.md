# Mô Hình Nhận Biết Búng Tay Bằng MediaPipe (Finger Snap Classifier)

Dự án xây dựng bộ dữ liệu thực tế và huấn luyện mô hình phân loại hành động **búng tay** sử dụng **Google MediaPipe HandLandmarker** (`mediapipe >= 1.2`).

## 1. Đầu ra của Model (Output Classes)

| Class ID | Class Key | Nhãn Tiếng Việt | Mô tả |
| :--- | :--- | :--- | :--- |
| `0` | `khong_bung_tay` | **Không có búng tay** | Bàn tay đứng yên, vẫy tay, đếm tiền, gõ ngón tay, xoay ngón tay, oẳn tù tì, vỗ tay, ngôn ngữ ký hiệu,... |
| `1` | `co_bung_tay` | **Có búng tay** | Động tác búng tay (ngón cái và ngón giữa/áp út chụm nén lực rồi bật trượt nhanh đập vào gốc ngón cái) |

### Tệp Model Đầu Ra Chính
- **Model phân loại búng tay**: [`models/finger_snap_model.joblib`](models/finger_snap_model.joblib) (gồm cả `temporal_classifier` cho chuỗi khung hình video/webcam và `single_frame_classifier` cho ảnh đơn, kèm ngưỡng quyết định tối ưu `threshold = 0.73`).
- **Model trích xuất bàn tay MediaPipe**: [`models/hand_landmarker.task`](models/hand_landmarker.task) (21 điểm mốc bàn tay 3D chính thức của Google MediaPipe).
- **Báo cáo đánh giá chi tiết**: [`models/model_metrics.json`](models/model_metrics.json) và biểu đồ [`data/processed/evaluation_plots.png`](data/processed/evaluation_plots.png).

---

## 2. Nguồn Dữ Liệu Thực Tế Đã Thu Thập (`408` Video)

Toàn bộ dữ liệu nằm trong [`data/raw/`](data/raw/) (chi tiết nguồn tại [`data/raw/sources_manifest.json`](data/raw/sources_manifest.json)):
- **Nhãn `1` — Có búng tay (`184` video người thật)**:
  - `Wikimedia Commons` (video cận cảnh động tác búng tay rõ nét).
  - `DeepMind Kinetics-600` (`val/finger snapping` & `train/finger snapping`).
- **Nhãn `0` — Không có búng tay (`224` video người thật thuộc 8 nhóm cử chỉ tay dễ nhầm lẫn - Hard Negatives)**:
  - `counting money` (miết ngón cái và ngón trỏ đếm tiền)
  - `drumming fingers` (gõ nhịp các ngón tay liên tục)
  - `twiddling fingers` (đan/xoay ngón tay)
  - `rock scissors paper` (oẳn tù tì nắm/xòe nhanh)
  - `sign language interpreting` (ngôn ngữ ký hiệu phức tạp)
  - `waving hand` (vẫy tay)
  - `clapping` (vỗ tay)
  - `cracking knuckles` (bẻ khớp ngón tay)

---

## 3. Kiến Trúc Đặc Trưng & Kết Quả Đánh Giá (Tập Test Độc Lập)

1. **Chuẩn hóa hệ trục tọa độ lòng bàn tay 3D bất biến**: Chuyển 21 điểm mốc MediaPipe về gốc cổ tay (`landmark 0`), chuẩn hóa tỷ lệ theo kích thước lòng bàn tay và chiếu lên hệ cơ sở trực chuẩn lòng bàn tay (bất biến với vị trí, khoảng cách camera, góc nghiêng và tay trái/phải).
2. **Đặc trưng động học ngược chiều của cú búng tay**: Cửa sổ thời gian `0.60s` được nội suy chuẩn hóa về `12` bước (`50ms/bước`, bất biến FPS), nắm bắt xung lực ngược chiều đặc trưng: khoảng cách chụm `d(4,12)` nhỏ trước khi búng, tiếp nối bởi ngón giữa lao nhanh vào gốc ngón cái (`d(12,2)` và `d(12,0)` giảm mạnh) đồng thời ngón cái bật ra (`d(4,0) - d(12,0)` tăng vọt).
3. **Huấn luyện Multiple-Instance Learning (MIL) + Hard-Negative Mining**: Tổ hợp `VotingClassifier` (`HistGradientBoosting` + `ExtraTrees` + `MLP`).

### Kết quả trên tập Test độc lập (54 video chưa từng xuất hiện khi train/val)
- **Window-Level ROC-AUC**: **`93.04%`** (`Accuracy = 90.85%`)
- **Video-Level PR-AUC**: **`88.39%`**
- **Video-Level ROC-AUC**: **`85.83%`**
- **Video-Level Precision**: **`88.89%`** (Độ đặc hiệu trên nhóm cử chỉ tay không búng đạt **`93.33%`** — `28/30` video âm tính khó được loại trừ chính xác)
- **Video-Level Accuracy**: **`81.48%`** (`F1 = 76.19%`)

---

## 4. Hướng Dẫn Sử Dụng

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy dự đoán bằng dòng lệnh (CLI)
```bash
# 1. Dự đoán trên tệp video (.mp4, .ogv, .avi, ...)
python src/predict.py --video data/raw/co_bung_tay/wikimedia_snapping_fingers.ogv

# 2. Dự đoán trực tiếp qua Webcam thời gian thực (bấm 'q' để thoát)
python src/predict.py --webcam

# 3. Dự đoán trên 1 ảnh tĩnh
python src/predict.py --image path/to/hand.jpg
```

### Tích hợp trực tiếp trong code Python
```python
from src.predict import FingerSnapRecognizer

recognizer = FingerSnapRecognizer(
    model_path="models/finger_snap_model.joblib",
    hand_task_path="models/hand_landmarker.task",
)

result = recognizer.predict_video("data/raw/co_bung_tay/wikimedia_snapping_fingers.ogv")
print(result["class_id"])    # 1 hoặc 0
print(result["class_name"])  # "co_bung_tay" hoặc "khong_bung_tay"
print(result["label_vi"])    # "Có búng tay" hoặc "Không có búng tay"
print(result["probability"]) # Xác suất dự đoán (0.0 -> 1.0)
print(result["snap_events"]) # Danh sách các khoảng thời gian (giây) xảy ra búng tay
```

---

## 5. Cấu Trúc Thư Mục Dự Án
```text
bungtay/
├── models/
│   ├── finger_snap_model.joblib   # Model nhận biết búng tay (ĐẦU RA CHÍNH)
│   ├── hand_landmarker.task       # Model MediaPipe HandLandmarker 3D
│   └── model_metrics.json         # Báo cáo kết quả đánh giá trên tập Test
├── src/
│   ├── download_data.py           # Tải dữ liệu video thực tế & MediaPipe task
│   ├── features.py                # Chuẩn hóa 3D MediaPipe & trích xuất đặc trưng động học
│   ├── extract_landmarks.py       # Trích xuất đa luồng điểm mốc bàn tay cho toàn bộ video
│   ├── train_model.py             # Huấn luyện MIL Ensemble + đánh giá + xuất model
│   └── predict.py                 # SDK & CLI suy luận trên Video, Ảnh tĩnh và Webcam
├── data/
│   ├── raw/                       # 408 video gốc (co_bung_tay / khong_bung_tay)
│   └── processed/                 # Bộ dữ liệu đặc trưng (.npz), cache và biểu đồ đánh giá
├── requirements.txt
└── README.md
```
