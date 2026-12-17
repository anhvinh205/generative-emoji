"""Fine-tune the Noto Gen U-Net attention layers with LoRA."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image
from tqdm.auto import trange

from engine import ROOT, caption, load_pipeline


def sample(path, size):
    with Image.open(path) as src:
        rgba = src.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    pixels = np.array(rgb.resize((size, size), Image.Resampling.LANCZOS))
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1


def save(unet, output):
    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(
        str(output), unet_lora_layers=state, weight_name="emoji-lora.safetensors",
        safe_serialization=True,
    )


def train(steps, size, seed, output, device):
    random.seed(seed)
    torch.manual_seed(seed)
    metadata = ROOT / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(
            f"Missing {metadata}. Run prepare_colab.py and train from the extracted zip (or Noto_Emoji_Colab.ipynb)."
        )
    with metadata.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or steps < 1:
        raise ValueError("Need images and a positive step count")
    pipe = load_pipeline(device)
    unet, vae, clip = pipe.unet, pipe.vae, pipe.text_encoder
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    for model in (unet, vae, clip):
        model.requires_grad_(False).eval()
    unet.add_adapter(LoraConfig(r=8, lora_alpha=8, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    unet.train()
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    gpu = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)
    progress = trange(steps)
    for step in progress:
        if step % len(rows) == 0:
            random.shuffle(rows)
        row = rows[step % len(rows)]
        pixels = sample(ROOT / "images" / row["file_name"], size).to(device, vae.dtype)
        ids = pipe.tokenizer(caption(row["prompt"]), padding="max_length", truncation=True,
                             max_length=pipe.tokenizer.model_max_length, return_tensors="pt").input_ids
        with torch.no_grad():
            embeddings = clip(ids.to(device))[0]
            latent = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latent)
            time = torch.randint(scheduler.config.num_train_timesteps, (1,), device=device)
            noisy = scheduler.add_noise(latent, noise, time)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.float16, enabled=gpu):
            prediction = unet(noisy, time, encoder_hidden_states=embeddings).sample
            loss = F.mse_loss(prediction.float(), noise.float())
        if not torch.isfinite(loss):
            raise FloatingPointError("Loss is not finite")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=round(loss.item(), 5))
        if (step + 1) % 100 == 0 or step + 1 == steps:
            save(unet, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--size", type=int, choices=[128, 256, 384, 512], default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    train(**vars(parser.parse_args()))
