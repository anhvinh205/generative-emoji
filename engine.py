"""Shared Stable Diffusion loading for the app and Colab training."""
from functools import lru_cache
from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionPipeline

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "models/noto-gen"
ADAPTER = ROOT / "models/emoji-lora.safetensors"


def load_pipeline(device="cpu", adapter=None):
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    pipe = StableDiffusionPipeline.from_single_file(
        str(BASE / "noto_gen.safetensors"), config=str(BASE),
        torch_dtype=dtype, local_files_only=True, use_safetensors=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    if adapter:
        pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name,
                               local_files_only=True, use_safetensors=True)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


@lru_cache(maxsize=1)
def _translator():
    from transformers import MarianMTModel, MarianTokenizer

    folder = ROOT / "models/vi-en"
    tokenizer = MarianTokenizer.from_pretrained(folder, local_files_only=True)
    model = MarianMTModel.from_pretrained(folder, local_files_only=True, weights_only=True)
    return tokenizer, model.eval()


def translate(prompt):
    tokenizer, model = _translator()
    with torch.inference_mode():
        ids = model.generate(**tokenizer(prompt, return_tensors="pt", truncation=True),
                             max_new_tokens=100, num_beams=3)
    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()


def caption(subject):
    return f"emoji of {subject.strip().rstrip('.')}, simplistic"


def generate(pipe, prompt, seed, steps, size, progress):
    def callback(_pipe, step, _timestep, tensors):
        progress(step + 1)
        return tensors

    with torch.inference_mode():
        return pipe(prompt=caption(prompt), height=size, width=size, guidance_scale=7.5,
                    num_inference_steps=steps, generator=torch.Generator().manual_seed(seed),
                    callback_on_step_end=callback).images[0]
