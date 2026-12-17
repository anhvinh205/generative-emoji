"""Pack only the selected local images, captions and Python files for Colab."""
import argparse
import csv
import io
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


CAPTIONS = ROOT / "data/demo/2D.csv"


def examples(captions=CAPTIONS):
    folder = ROOT / "2D/png/512"
    seen = set()
    with captions.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["file_name"]
            if not re.fullmatch(r"emoji_u[0-9a-f_]+\.png", name) or name in seen or not row["prompt"].strip():
                raise ValueError(f"Invalid caption or duplicate image: {name}")
            seen.add(name)
            path = folder / name
            if not path.is_file():
                raise FileNotFoundError(path)
            yield path, row["prompt"].strip()


def pack(captions=CAPTIONS, output=ROOT / "runs/demo/noto-2D.zip"):
    output.parent.mkdir(exist_ok=True, parents=True)
    rows = list(examples(captions))
    if not rows:
        raise ValueError("No captions")
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["file_name", "prompt"])
    for image, subject in rows:
        writer.writerow([image.name, subject])
    with zipfile.ZipFile(output, "w") as archive:
        for script in ["engine.py", "train.py", "download_model.py"]:
            archive.write(ROOT / script, script)
        archive.writestr("metadata.csv", table.getvalue())
        for image, _ in rows:
            archive.write(image, "images/" + image.name)
    print(len(rows), "images:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", type=Path, default=CAPTIONS)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/demo/noto-2D.zip")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("--output must end in .zip")
    pack(args.captions, args.output)
