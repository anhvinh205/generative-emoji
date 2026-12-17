"""Local text-to-emoji demo for chapter 54."""
import os
import secrets
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")


@lru_cache(maxsize=1)
def pipeline():
    import engine
    return engine.load_pipeline(adapter=engine.ADAPTER if engine.ADAPTER.is_file() else None)


def draw(prompt, language):
    import engine

    subject = prompt.strip()
    if not 1 <= len(subject) <= 240:
        raise ValueError("Hãy nhập từ 1 đến 240 ký tự.")
    if language == "Tiếng Việt":
        subject = engine.translate(subject)
    return engine.generate(pipeline(), subject, secrets.randbits(32), 12, 384, lambda _: None)


def build():
    import gradio as gr

    # Check the path directly so UI startup stays decoupled from heavy torch/diffusers imports.
    adapter = Path(__file__).resolve().parent / "models/emoji-lora.safetensors"
    lora_note = f" Đang tích hợp LoRA `{adapter.name}`." if adapter.is_file() else ""
    with gr.Blocks(title="Noto · Tạo emoji") as demo:
        gr.Markdown(
            f"# Tạo emoji 2D từ mô tả\nMô tả chủ thể, màu sắc và biểu cảm.{lora_note} Lần đầu cần thêm thời gian để nạp Stable Diffusion."
        )
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(label="Mô tả emoji", lines=3,
                    value="Một chú mèo cầu vồng đang cười, mắt nhắm, nền tối")
                language = gr.Radio(["Tiếng Việt", "English"], value="Tiếng Việt", label="Ngôn ngữ")
                button = gr.Button("Tạo emoji", variant="primary")
            result = gr.Image(label="Emoji mới", format="png", interactive=False)
        button.click(draw, [prompt, language], result, concurrency_limit=1)
    return demo


if __name__ == "__main__":
    build().queue().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=7860, share=False)

