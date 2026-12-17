import sys
from types import SimpleNamespace

import pytest

import demo
import prepare_colab


def test_demo_pairs():
    style = "2D"
    path = prepare_colab.ROOT / "data/demo" / (style + ".csv")
    rows = list(prepare_colab.examples(path))
    assert len(rows) == len({p for p, _ in rows}) == 224
    assert all(p.is_file() and style in text for p, text in rows)


def test_demo_prompt(monkeypatch):
    monkeypatch.setitem(sys.modules, "engine", SimpleNamespace(
        translate=lambda prompt: "cat" if prompt == "mèo" else "",
        generate=lambda pipe, text, seed, steps, size, callback: (text, size)))
    monkeypatch.setattr(demo, "pipeline", lambda: None)
    assert demo.draw(" mèo ", "Tiếng Việt") == ("cat", 384)
    assert demo.draw("dog", "English") == ("dog", 384)
    with pytest.raises(ValueError):
        demo.draw(" ", "English")


def test_colab_payload(tmp_path):
    import ast
    import csv
    import io
    import json
    import zipfile

    output = tmp_path / "demo.zip"
    prepare_colab.pack(output=output)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        pairs = list(csv.DictReader(io.StringIO(z.read("metadata.csv").decode("utf8"))))
        assert len(pairs) == 224
        for row in pairs:
            name = row["file_name"]
            assert z.read("images/" + name) == (prepare_colab.ROOT/"2D/png/512"/name).read_bytes()
        for script in ("engine.py", "train.py", "download_model.py"):
            ast.parse(z.read(script))
    nb = json.loads((prepare_colab.ROOT/"Noto_Emoji_Colab.ipynb").read_text(encoding="utf8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))


def test_reject_duplicate(tmp_path):
    captions = tmp_path / "duplicates.csv"
    first = prepare_colab.CAPTIONS.read_text(encoding="utf8").splitlines()[1]
    captions.write_text("file_name,prompt\n" + (first+"\n")*2, encoding="utf8")
    with pytest.raises(ValueError):
        list(prepare_colab.examples(captions))


def test_demo_pipeline_adapter(monkeypatch, tmp_path):
    seen = []
    adapter = tmp_path / "emoji-lora.safetensors"
    monkeypatch.setitem(sys.modules, "engine", SimpleNamespace(
        ADAPTER=adapter,
        load_pipeline=lambda adapter=None: seen.append(adapter) or "pipe",
    ))
    demo.pipeline.cache_clear()
    try:
        assert demo.pipeline() == "pipe"
        adapter.write_bytes(b"lora")
        demo.pipeline.cache_clear()
        assert demo.pipeline() == "pipe"
        assert seen == [None, adapter]
    finally:
        demo.pipeline.cache_clear()
