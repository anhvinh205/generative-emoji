# Noto · Tạo emoji 2D từ mô tả

Nhập mô tả bằng tiếng Việt hoặc tiếng Anh để tạo một ảnh PNG mới. Ứng dụng dùng [Noto Gen](https://huggingface.co/theminji/noto-gen), bản Stable Diffusion 1.5 đã được tinh chỉnh cho emoji Noto. Mô tả tiếng Việt được dịch trên máy bằng [OPUS-MT Việt–Anh](https://huggingface.co/Helsinki-NLP/opus-mt-vi-en).

![Ảnh mẫu do Noto Gen tạo từ mô tả mèo cam đeo kính râm](data/sample-cat.png)

## Chạy demo Gradio theo chương 54

Trong terminal PowerShell của VS Code tại thư mục dự án, dùng Python 3.11. Nếu máy đã có môi trường và trọng số, chỉ cần lệnh cuối.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe demo.py
```

Mở [Gradio trên máy](http://127.0.0.1:7860), nhập mô tả và bấm **Tạo emoji**. Thử “Một chú mèo cầu vồng đang cười, mắt nhắm, nền tối”. Kết quả là một ảnh PNG 384 × 384. Lần đầu cần nạp mô hình. Nhấn Ctrl+C để dừng. Không cần chạy Docker hay huấn luyện để thử mô hình nền.

## Huấn luyện trên Colab nếu muốn dùng phong cách riêng

Dữ liệu gồm 224 ảnh PNG trong [2D/png/512](2D/png/512) được chọn theo [bảng mô tả](data/demo/2D.csv). Để tạo lại gói `runs/demo/noto-2D.zip`, chạy lệnh dưới đây.

```powershell
python prepare_colab.py
```

1. Tải [Noto_Emoji_Colab.ipynb](Noto_Emoji_Colab.ipynb) lên Colab, chọn GPU T4 và chạy các ô theo thứ tự.
2. Chọn `runs/demo/noto-2D.zip`. Gói chứa ảnh, metadata.csv và mã huấn luyện. Notebook chuẩn hóa ảnh, dùng CLIP và VAE cố định, học dự đoán nhiễu bằng LoRA trên U-Net của Stable Diffusion. Một lượt mặc định là 224 bước cho gói mẫu.
3. Lưu `emoji-lora.safetensors` vào `models`, khởi động lại Gradio để dùng LoRA. Để dùng lại mô hình nền, chuyển tệp LoRA ra ngoài thư mục và khởi động lại.

## Docker tùy chọn

Khi đã tải mô hình, chạy `docker compose up -d --build --wait`, sau đó mở [Gradio trên Docker](http://127.0.0.1:8080). Nếu thay trọng số, chạy `docker compose restart web`. Dừng dịch vụ bằng `docker compose down`.

## Kiểm thử

Cài bằng `python -m pip install -r requirements-test.txt`. Chạy `python -m pytest -q tests` hoặc `make test`. GitHub Actions kiểm tra dữ liệu, gói Colab và luồng nhập mô tả mà không cần tải trọng số.

## Nguồn và giấy phép

Ảnh lấy từ [Google Fonts Noto Emoji](https://github.com/googlefonts/noto-emoji). Xem [giấy phép đồ họa](2D/LICENSE), [giấy phép gốc](LICENSE), [tác giả](docs/AUTHORS) và [người đóng góp](docs/CONTRIBUTORS).
