# Soluna — nhận diện Mặt Trời / Mặt Trăng bằng YOLO (30 FPS)

Camera điện thoại → YOLO (ONNX) chạy ngay trong trình duyệt → vẽ khung. Không cần server AI.

## Chạy
1. Cài một lần (cần Python 3), chạy tại thư mục này (`soluna_model/`):
   ```
   py -3 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. Chạy server:
   ```
   .venv\Scripts\python server.py
   ```
3. Điện thoại cùng Wi-Fi: mở `https://<IP-laptop>:8000` (IP hiện trong cửa sổ server), bấm **Nâng cao → Tiếp tục truy cập** (chứng chỉ tự ký, không cần cài gì).
4. Bấm **Bật camera**. Góc trái hiện FPS, thời gian suy luận và backend (webgpu/webgl/wasm).

Firewall chặn thì chạy (Admin): `netsh advfirewall firewall add rule name="Soluna" dir=in action=allow protocol=TCP localport=8000 profile=private`

## Huấn luyện model
Mọi thứ về huấn luyện nằm trong `model/`:
- `model/data/` dữ liệu YOLO (train/valid/test + `data.yaml`; lớp 0 = moon, 1 = sun). Nguồn và giấy phép: xem `data/README.txt`.
- `model/` còn có kết quả lần train hiện tại: biểu đồ, `results.csv`, `args.yaml`, `weights/soluna-model.pt` (trọng số gốc).

Train lại (Google Colab, GPU T4): nén `model/data/` thành zip, đưa lên Colab/Drive, rồi:
```python
!pip install ultralytics
from ultralytics import YOLO
YOLO("yolov8n.pt").train(data="/content/data/data.yaml", epochs=80, imgsz=320, batch=32)
# Ultralytics tự đặt tên file là best.pt / best.onnx; đổi tên thành soluna-model.* khi chép về
YOLO("runs/detect/train/weights/best.pt").export(format="onnx", imgsz=320, simplify=True, opset=12)
```
(`data.yaml` dùng `path: .`; nếu Colab báo không thấy ảnh, đổi `path` thành đường dẫn tuyệt đối.)
Rồi đổi tên file thành `soluna-model.onnx` và chép vào `model/weights/` — ứng dụng chỉ cần đúng file này.

## Chỉnh nhanh
- `index.html` → `CFG`: `size` (phải bằng `imgsz` khi export), `classes` (đúng thứ tự `data.yaml`), `conf`.
- Tham số URL: `?ep=wasm|webgl|webgpu` ép backend, `?size=256` giảm kích thước để nhanh hơn (export lại cùng cỡ), `?conf=0.5`.
- Chưa đủ 30 FPS: giảm `imgsz` xuống 256/224, hoặc dùng `webgpu`/`webgl` thay `wasm`.

## Cấu trúc
```
soluna_model/
  index.html           camera + YOLO ONNX + vẽ khung
  server.py            HTTPS tĩnh, chứng chỉ tự ký lưu ngoài dự án: %LOCALAPPDATA%\soluna\certs (chỉ cần thư viện cryptography)
  requirements.txt
  model/
    data/              dữ liệu huấn luyện (train / valid / test)
    weights/
      soluna-model.onnx   model đang dùng (server chỉ phục vụ file .onnx ở đây)
      soluna-model.pt     trọng số gốc
    results.csv, results.png, confusion_matrix.png, ...   kết quả huấn luyện
```
Trang tải `onnxruntime-web` từ CDN nên điện thoại cần có Internet ở lần mở đầu.
