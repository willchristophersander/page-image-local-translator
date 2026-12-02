"""Pinned translator weights. They are fetched once into models/ and stay out of git.

    python -m app.models
"""

from __future__ import annotations

import os
import sys
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("IMGTR_MODELS", Path(__file__).resolve().parent.parent / "models"))
_LOCK = threading.Lock()


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    files: tuple[str, ...]
    license: str
    role: str


SOURCES: dict[str, Source] = {
    "translator": Source(
        "Kadonox/fugumt-ja-en-onnx",
        "9b09cd7e6263223ac4a5988da1d881ef02b55be8",
        ("onnx/encoder_model_quantized.onnx", "onnx/decoder_model_quantized.onnx", "onnx/decoder_with_past_model_quantized.onnx", "source.spm", "target.spm", "vocab.json", "config.json"),
        "CC BY-SA 4.0",
        "Japanese to English",
    ),
    # NLLB-200 distilled 600M, int8, converted for CTranslate2. The weights
    # are licensed for non-commercial use.
    "nllb": Source(
        "JustFrederik/nllb-200-distilled-600M-ct2-int8",
        "302d78f00e6fdb50a1064059df7c392b735e9d05",
        ("model.bin", "sentencepiece.bpe.model", "shared_vocabulary.txt", "config.json"),
        "CC-BY-NC-4.0",
        "many languages to English",
    ),
}


def model_file(name: str, file: str) -> Path:
    source = SOURCES[name]
    if file not in source.files:
        raise KeyError(f"{file} is not listed for {name}")
    target = ROOT / name / file
    if target.exists():
        return target
    with _LOCK:
        if target.exists():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{source.repo}/resolve/{source.revision}/{file}"
        print(f"fetching {source.repo} {file}", file=sys.stderr, flush=True)
        partial = target.with_suffix(target.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "page-image-local-translator/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
        partial.rename(target)
    return target


THREADS = int(os.environ.get("IMGTR_THREADS", "4"))
_pool_ready = False


def open_session(path: Path):
    import onnxruntime as ort

    global _pool_ready
    options = ort.SessionOptions()
    options.log_severity_level = 3
    with _LOCK:
        if not _pool_ready:
            ort.set_global_thread_pool_sizes(THREADS, 1)
            _pool_ready = True
    options.use_per_session_threads = False
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def main() -> int:
    for name, source in SOURCES.items():
        for file in source.files:
            path = model_file(name, file)
            print(f"{name:20s} {path.stat().st_size / 1e6:7.1f} MB  {source.repo}  ({source.license})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
