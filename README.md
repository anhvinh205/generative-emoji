# Generative Emoji · Tạo Emoji 2D Noto từ Mô Tả

Ứng dụng tạo ảnh **emoji 2D phong cách Google Noto** từ mô tả văn bản bằng **Tiếng Việt** hoặc **Tiếng Anh**, chạy cục bộ hoàn toàn offline sau khi tải trọng số. Dự án kết hợp **Stable Diffusion 1.5 (Noto Gen)**, mô hình dịch máy cục bộ **OPUS-MT Việt–Anh**, giao diện web **Gradio**, và quy trình tinh chỉnh **LoRA** trên Google Colab.

![Ảnh mẫu do Noto Gen tạo từ mô tả mèo cam đeo kính râm](data/sample-cat.png)

---

## Tính năng chính

- **Hỗ trợ song ngữ Việt / Anh**: Mô tả tiếng Việt được dịch tự động sang tiếng Anh ngay trên máy bằng `Helsinki-NLP/opus-mt-vi-en` (không cần gọi API ngoài), có cache mô hình dịch trong RAM (`@lru_cache`) để các lượt dịch tiếp theo chỉ mất ~0,2 giây.
- **Chạy cục bộ, hoàn toàn offline**: Thiết lập sẵn `HF_HUB_OFFLINE=1` và tắt telemetry của Gradio; sau khi tải trọng số một lần, ứng dụng hoạt động không cần kết nối Internet.
- **Tích hợp LoRA linh hoạt**: Tự động phát hiện và nạp `models/emoji-lora.safetensors` khi khởi động, đồng thời hiển thị trạng thái LoRA ngay trên giao diện web.
- **Đóng gói sẵn quy trình huấn luyện trên Colab**: Kèm kho 3.750 ảnh PNG 512×512, bộ 224 chú thích chuẩn hóa (`data/demo/2D.csv`), script đóng gói (`prepare_colab.py`) và notebook Colab (`Noto_Emoji_Colab.ipynb`).
- **Hỗ trợ Docker & CI**: Có sẵn `Dockerfile`, `compose.yaml` (kèm healthcheck) và GitHub Actions kiểm thử tự động không cần tải trọng số nặng.

---

## Kiến trúc & Thông số kỹ thuật

| Thành phần | Chi tiết |
| --- | --- |
| **Mô hình nền (Text-to-Image)** | [`theminji/noto-gen`](https://huggingface.co/theminji/noto-gen) (Stable Diffusion 1.5 tinh chỉnh cho Noto Emoji, revision `c4d2d4bbc61423a20faea1d5b0783282280db388`, ~2,13 GB, kiểm tra SHA-256) |
| **Mô hình dịch Việt–Anh** | [`Helsinki-NLP/opus-mt-vi-en`](https://huggingface.co/Helsinki-NLP/opus-mt-vi-en) (revision `c8d2853e77f5fae31124d993e0b35176b1c8914e`, ~289 MB, kiểm tra SHA-256) |
| **Scheduler & Suy luận** | `EulerAncestralDiscreteScheduler`, `12` bước khử nhiễu, kích thước `384×384` PNG, `guidance_scale = 7.5`, seed ngẫu nhiên 32-bit |
| **Khuôn mẫu prompt** | `emoji of <subject>, simplistic` (độ dài đầu vào 1–240 ký tự) |
| **Chế độ phần cứng mặc định** | CPU (`torch.float32`, giới hạn tối đa 6 luồng CPU để tránh nghẽn máy); hỗ trợ GPU (`torch.float16`) khi gọi `load_pipeline(device="cuda")` |
| **Huấn luyện LoRA (`train.py`)** | LoRA trên các lớp attention của U-Net (`to_k`, `to_q`, `to_v`, `to_out.0`), `r = 8`, `lora_alpha = 8`, giữ cố định VAE & CLIP, `AdamW (lr=1e-4)`, hàm mất mát MSE, gradient checkpointing |
| **Giao diện web** | Gradio `5.49.1` (`concurrency_limit = 1`), cổng `7860` (chạy trực tiếp) hoặc `8080` (Docker) |

---

## Cấu trúc dự án

```text
generative-emoji/
├── .github/workflows/ci.yml   # GitHub Actions: chạy pytest trên Python 3.11
├── .vscode/                   # Cấu hình và Tasks chạy nhanh Gradio / Docker trong VS Code
├── 2D/
│   ├── LICENSE                # Giấy phép Apache 2.0 cho bộ ảnh Noto Emoji
│   └── png/512/               # 3.750 ảnh emoji PNG gốc (512×512)
├── data/
│   ├── demo/2D.csv            # 224 cặp (tên ảnh, mô tả tiếng Anh) dùng để train LoRA
│   └── sample-cat.png         # Ảnh kết quả mẫu
├── docs/                      # Danh sách tác giả (AUTHORS) & người đóng góp (CONTRIBUTORS)
├── tests/
│   └── test_demo.py           # 5 bài kiểm thử đơn vị (dữ liệu, prompt, gói Colab, nạp LoRA)
├── demo.py                    # Ứng dụng web Gradio
├── engine.py                  # Nạp Stable Diffusion, LoRA, bộ dịch Việt–Anh (có cache) và hàm sinh ảnh
├── download_model.py          # Tải mô hình nền & bộ dịch từ Hugging Face (hỗ trợ resume + kiểm tra SHA-256)
├── prepare_colab.py           # Đóng gói ảnh, metadata.csv và mã Python thành runs/demo/noto-2D.zip
├── train.py                   # Script huấn luyện LoRA trên U-Net (chạy trên gói đã giải nén / Colab GPU)
├── Noto_Emoji_Colab.ipynb     # Notebook Google Colab hướng dẫn train LoRA từng bước
├── requirements-ai.txt        # Thư viện AI cốt lõi (diffusers, transformers, peft, safetensors...)
├── requirements-demo.txt      # Phụ thuộc cho ứng dụng Gradio + dịch thuật
├── requirements-test.txt      # Phụ thuộc kiểm thử (pytest)
├── Dockerfile                 # Image chạy ứng dụng bằng Python 3.11 + PyTorch CPU
├── compose.yaml               # Cấu hình Docker Compose (mount ./models chỉ đọc)
├── Makefile                   # Lệnh tắt `make test`
└── LICENSE                    # Giấy phép SIL Open Font License 1.1 gốc
```

> **Lưu ý về tệp cục bộ (không đẩy lên GitHub):** Các thư mục `.venv/`, `models/` (~2,4 GB trọng số), `runs/` (gói ZIP & kết quả train) và `outputs/` được liệt kê trong [`.gitignore`](.gitignore) để giữ repository gọn nhẹ.

---

## Yêu cầu hệ thống

- **Python**: `3.11` (khuyến nghị đúng bản 3.11 để khớp với `Dockerfile` và CI).
- **Dung lượng đĩa trống**: Tối thiểu ~4 GB (cho môi trường ảo `.venv` và ~2,42 GB trọng số trong `models/`).
- **RAM**: Khuyến nghị từ 8 GB trở lên khi suy luận trên CPU.
- **Thời gian sinh ảnh tham khảo**:
  - Trên **CPU**: khoảng ~1 phút cho mỗi ảnh `384×384` (lần đầu tiên cần thêm ~5–10 giây để nạp Stable Diffusion vào RAM).
  - Trên **GPU (Colab T4 / CUDA)**: vài giây cho mỗi ảnh.

---

## Cài đặt & Chạy trực tiếp trên máy

### Windows (PowerShell)

```powershell
# 1. Clone dự án
git clone https://github.com/anhvinh205/generative-emoji.git
cd generative-emoji

# 2. Tạo và cài đặt môi trường ảo Python 3.11
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt

# 3. Tải mô hình nền Noto Gen (~2,13 GB) và bộ dịch Việt–Anh (~289 MB)
.\.venv\Scripts\python.exe download_model.py

# 4. Khởi chạy giao diện web Gradio
.\.venv\Scripts\python.exe demo.py
```

### Linux / macOS

```bash
git clone https://github.com/anhvinh205/generative-emoji.git
cd generative-emoji

python3.11 -m venv .venv
./.venv/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
./.venv/bin/python -m pip install -r requirements-demo.txt
./.venv/bin/python download_model.py
./.venv/bin/python demo.py
```

Sau khi khởi chạy thành công:
1. Mở trình duyệt tại **`http://127.0.0.1:7860`**.
2. Chọn ngôn ngữ **Tiếng Việt** hoặc **English**, nhập mô tả (ví dụ: *"Một chú mèo cầu vồng đang cười, mắt nhắm, nền tối"*) và bấm **Tạo emoji**.
3. Nhấn `Ctrl + C` trong terminal để dừng server.

> **Mẹo cho VS Code:** Bạn có thể mở Command Palette (`Ctrl+Shift+P`) → **Tasks: Run Task** để chạy nhanh các tác vụ định nghĩa sẵn trong [`.vscode/tasks.json`](.vscode/tasks.json) (chạy Gradio, bật/tắt Docker).

---

## Chạy bằng Docker (Tùy chọn)

Đảm bảo đã mở **Docker Desktop** và đã chạy `download_model.py` để có sẵn thư mục `models/` trên máy (vì `compose.yaml` mount `./models:/app/models:ro`):

```powershell
# Build và khởi động container (chờ healthcheck sẵn sàng)
docker compose up -d --build --wait

# Khởi động lại container sau khi thêm/gỡ tệp LoRA trong models/
docker compose restart web

# Dừng và gỡ container
docker compose down
```

Mở trình duyệt tại **`http://127.0.0.1:8080`**.

---

## Huấn luyện & Tích hợp LoRA tùy chỉnh (Google Colab)

Nếu bạn muốn tinh chỉnh thêm phong cách 2D riêng trên GPU miễn phí của Google Colab:

1. **(Tùy chọn) Chỉnh sửa tập dữ liệu**: Chỉnh sửa hoặc bổ sung các cặp `(file_name, prompt)` bằng tiếng Anh trong [`data/demo/2D.csv`](data/demo/2D.csv) (ảnh tương ứng nằm trong `2D/png/512/`).
2. **Đóng gói dữ liệu cho Colab**:
   ```powershell
   .\.venv\Scripts\python.exe prepare_colab.py
   ```
   Lệnh này tạo tệp `runs/demo/noto-2D.zip` chứa `images/` (224 ảnh PNG), `metadata.csv`, `engine.py`, `train.py` và `download_model.py`.
3. **Huấn luyện trên Colab GPU**:
   - Tải [`Noto_Emoji_Colab.ipynb`](Noto_Emoji_Colab.ipynb) lên [Google Colab](https://colab.research.google.com/).
   - Chọn **Runtime → Change runtime type → T4 GPU**.
   - Chạy lần lượt các ô: tải lên `runs/demo/noto-2D.zip`, tải mô hình nền, huấn luyện mặc định 1 epoch (`224` bước, `size=384`, `seed=42`; giảm `size=256` nếu thiếu VRAM) và tải về tệp `emoji-lora.safetensors`.
4. **Tích hợp vào ứng dụng**:
   - Chép tệp `emoji-lora.safetensors` vào thư mục `models/` (`models/emoji-lora.safetensors`).
   - Khởi động lại `demo.py` (hoặc `docker compose restart web`). Giao diện sẽ tự động hiển thị **`Đang tích hợp LoRA emoji-lora.safetensors.`** và áp dụng trọng số LoRA.
   - Để quay lại mô hình nền gốc, chỉ cần di chuyển hoặc xóa `models/emoji-lora.safetensors` khỏi thư mục `models/` rồi khởi động lại.

---

## Kiểm thử & CI

Cài đặt `pytest` và chạy toàn bộ bộ kiểm thử (không cần tải mô hình hay GPU):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q tests
```

Hoặc chạy `make test` nếu máy có cài `make`.

Bộ kiểm thử trong [`tests/test_demo.py`](tests/test_demo.py) kiểm tra 5 hạng mục:
1. `test_demo_pairs`: Xác nhận đủ 224 ảnh duy nhất, tồn tại trên đĩa và khớp nhãn phong cách `2D` trong `data/demo/2D.csv`.
2. `test_demo_prompt`: Kiểm tra luồng dịch Tiếng Việt / giữ nguyên Tiếng Anh, kích thước đầu ra `384` và chặn prompt rỗng.
3. `test_colab_payload`: Đóng gói thử `noto-2D.zip`, kiểm tra tính toàn vẹn ZIP, khớp byte ảnh và kiểm tra cú pháp AST cho các script + mọi ô code trong `Noto_Emoji_Colab.ipynb`.
4. `test_reject_duplicate`: Đảm bảo `prepare_colab.py` báo lỗi nếu CSV bị trùng tên ảnh.
5. `test_demo_pipeline_adapter`: Đảm bảo `demo.pipeline()` tự động nạp `engine.ADAPTER` khi tệp LoRA tồn tại và truyền `None` khi không có tệp.

Workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) tự động chạy các bài kiểm thử này trên `ubuntu-latest` (Python 3.11) mỗi khi có `push` hoặc `pull_request` vào nhánh `main`.

---

## Xử lý sự cố thường gặp

- **`FileNotFoundError` hoặc lỗi thiếu file trong `models/` khi chạy `demo.py`**: Chạy `.\.venv\Scripts\python.exe download_model.py` để tải đầy đủ trọng số (script hỗ trợ tải tiếp nếu bị ngắt mạng).
- **`FileNotFoundError: Missing ...\metadata.csv` khi chạy `train.py`**: `train.py` chỉ dùng để chạy bên trong thư mục đã giải nén từ `runs/demo/noto-2D.zip` (hoặc trên Google Colab qua `Noto_Emoji_Colab.ipynb`), không chạy trực tiếp ở thư mục gốc dự án.
- **Lệnh `train.py --device cuda` báo lỗi không có GPU**: Môi trường `.venv` mặc định cài `torch` bản CPU. Hãy huấn luyện trên Google Colab GPU hoặc cài PyTorch bản CUDA nếu máy có card NVIDIA.
- **Sinh ảnh lâu trên máy không có GPU**: Ở chế độ CPU, 12 bước `384×384` mất khoảng ~1 phút. Bạn có thể chọn ngôn ngữ **English** để bỏ qua bước dịch (từ lần 2 trở đi dịch tiếng Việt cũng đã được cache nên chỉ tốn ~0,2s), hoặc chạy trực tiếp ô số 4 trong `Noto_Emoji_Colab.ipynb` trên GPU T4.

---

## Nguồn & Giấy phép

- **Bộ ảnh emoji gốc**: Lấy từ [Google Fonts Noto Emoji](https://github.com/googlefonts/noto-emoji).
  - Đồ họa PNG: [Apache License 2.0 (`2D/LICENSE`)](2D/LICENSE)
  - Giấy phép font gốc: [SIL Open Font License 1.1 (`LICENSE`)](LICENSE)
  - Ghi nhận đóng góp: [`docs/AUTHORS`](docs/AUTHORS), [`docs/CONTRIBUTORS`](docs/CONTRIBUTORS)
- **Mô hình AI sử dụng**:
  - [`theminji/noto-gen`](https://huggingface.co/theminji/noto-gen)
  - [`Helsinki-NLP/opus-mt-vi-en`](https://huggingface.co/Helsinki-NLP/opus-mt-vi-en)
