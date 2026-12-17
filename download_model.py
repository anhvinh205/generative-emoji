"""Download the pinned Noto Gen checkpoint and Diffusers configs without a token."""
import hashlib
import time
import urllib.request
from pathlib import Path

MODEL = "theminji/noto-gen"
REVISION = "c4d2d4bbc61423a20faea1d5b0783282280db388"
SHA256 = "06e175ab20ac118de838d6acc721c63c56b28d83d584c57e3bafcb2c97f3b8d9"
ROOT = Path(__file__).resolve().parent / "models" / "noto-gen"
FILES = (
    "noto_gen.safetensors", "model_index.json", "scheduler/scheduler_config.json",
    "text_encoder/config.json", "tokenizer/merges.txt", "tokenizer/vocab.json",
    "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json",
    "unet/config.json", "vae/config.json",
)


def valid(path, checksum):
    if not path.is_file() or not path.stat().st_size:
        return False
    if not checksum:
        return True
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == checksum


def download(name, repository, revision, root, checksum=None):
    dest = root / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if valid(dest, checksum):
        return
    part = dest.with_suffix(dest.suffix + ".partial")
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{name}"
    for attempt in range(5):
        offset = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                append = offset > 0 and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise OSError("Unexpected download offset")
                with part.open("ab" if append else "wb") as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                        if out.tell() % (128 * 1024**2) == 0:
                            print(name, out.tell() // 1024**2, "MiB", flush=True)
            if valid(part, checksum):
                part.replace(dest)
                print(name, "OK", flush=True)
                return
            raise OSError("Incomplete file or checksum mismatch")
        except OSError as err:
            if getattr(err, "code", None) == 416 and part.exists():
                part.unlink()
            if attempt == 4:
                raise
            print(f"Retry {name}: {err}", flush=True)
            time.sleep(2 ** attempt)


def download_translator():
    for name in ("pytorch_model.bin", "source.spm", "target.spm", "vocab.json",
                 "config.json", "generation_config.json", "tokenizer_config.json"):
        download(name, "Helsinki-NLP/opus-mt-vi-en", "c8d2853e77f5fae31124d993e0b35176b1c8914e",
                 ROOT.parent / "vi-en",
                 "b824e712e1668a5387d897cdd55f58ef45431bd61b14298d0426650cda4de58d"
                 if name.endswith(".bin") else None)


def download_base():
    for name in FILES:
        download(name, MODEL, REVISION, ROOT, SHA256 if name.endswith(".safetensors") else None)


if __name__ == "__main__":
    download_base()
    download_translator()
