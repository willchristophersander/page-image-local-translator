"""Translate the lines of one picture on this machine.

Japanese uses the FuguMT model the image pipeline already runs. Every other
language the extension reads uses NLLB-200 distilled 600M, int8. The picture
itself never comes here: the extension has already read it.

The NLLB session is limited to one worker thread. With more than one, a
later language's English comes back with pieces of an earlier script mixed
into it. Each sentence also gets its own target-prefix list. One shared list
is appended to in place, so every sentence in the batch continues the first.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from functools import lru_cache

from app.models import ROOT, model_file
from app.translate import translate_texts

# Extension language code -> NLLB source tag. Japanese is not here.
TAGS = {
    "zh": "zho_Hans",
    "zh-Hant": "zho_Hant",
    "ko": "kor_Hang",
    "ar": "arb_Arab",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "cs": "ces_Latn",
    "sv": "swe_Latn",
    "da": "dan_Latn",
    "no": "nob_Latn",
    "hr": "hrv_Latn",
    "sk": "slk_Latn",
    "sl": "slv_Latn",
    "id": "ind_Latn",
    "lt": "lit_Latn",
    "tr": "tur_Latn",
    "ro": "ron_Latn",
    "hu": "hun_Latn",
    "fi": "fin_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "bg": "bul_Cyrl",
    "hi": "hin_Deva",
    "mr": "mar_Deva",
    "el": "ell_Grek",
    "th": "tha_Thai",
    "ta": "tam_Taml",
    "te": "tel_Telu",
}

_NLLB_FILES = ("model.bin", "sentencepiece.bpe.model", "shared_vocabulary.txt", "config.json")
_LOCK = threading.Lock()
_SPACE = re.compile(r"\s+")
_BEFORE_MARK = re.compile(r"\s+([.,!?;:])")
_APOSTROPHE = re.compile(r"\s+'")


def lines_ready() -> bool:
    """True once the many-to-English files are on disk. Does not download them."""
    directory = ROOT / "nllb"
    return all((directory / name).exists() for name in _NLLB_FILES)


def _tidy(text: str) -> str:
    text = _SPACE.sub(" ", text).strip()
    text = _APOSTROPHE.sub("'", text)
    return _BEFORE_MARK.sub(r"\1", text)


def _latin_enough(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return True
    return sum(char.isascii() for char in letters) / len(letters) >= 0.85


def _fits(source: str, english: str) -> bool:
    """A short sign should not come back as a paragraph. CJK has no spaces,
    so a line of a few characters counts as a few words."""
    if re.search(r"\s", source):
        source_words = len(source.split())
    else:
        source_words = max(1, (len(source) + 1) // 2)
    return len(english.split()) <= max(8, source_words * 4)


class Nllb:
    def __init__(self) -> None:
        import ctranslate2
        import sentencepiece

        for name in _NLLB_FILES:
            model_file("nllb", name)
        directory = ROOT / "nllb"
        self.pieces = sentencepiece.SentencePieceProcessor(model_file=str(directory / "sentencepiece.bpe.model"))
        self.vocab = set((directory / "shared_vocabulary.txt").read_text(encoding="utf-8").splitlines())
        self.session = ctranslate2.Translator(str(directory), device="cpu", inter_threads=1, intra_threads=1)

    def translate(self, tag: str, texts: list[str]) -> list[str]:
        sources = []
        for text in texts:
            pieces = [piece if piece in self.vocab else "<unk>" for piece in self.pieces.encode(text, out_type=str)]
            sources.append([tag, *pieces, "</s>"])
        results = self.session.translate_batch(
            sources,
            target_prefix=[["eng_Latn"] for _ in texts],
            beam_size=2,
            num_hypotheses=2,
            max_decoding_length=32,
        )
        output = []
        for source, result in zip(texts, results):
            chosen = ""
            for hypothesis in result.hypotheses:
                tokens = [token for token in hypothesis if token not in ("eng_Latn", "</s>")]
                text = _tidy(self.pieces.decode(tokens))
                if text and _latin_enough(text) and _fits(source, text):
                    chosen = text
                    break
            output.append(chosen)
        return output


@lru_cache(maxsize=1)
def _model() -> Nllb:
    return Nllb()


def translate_lines(lines: list[dict]) -> list[str]:
    """One English string per line, in the same order. A line with no source,
    or a language this app does not translate, comes back empty, except
    English, which is returned as written."""
    prepared = [(str(item.get("code") or ""), unicodedata.normalize("NFKC", str(item.get("source") or "")).strip()) for item in lines]
    with _LOCK:
        japanese = [index for index, (code, source) in enumerate(prepared) if code == "ja" and source]
        japanese_out = dict(zip(japanese, translate_texts([prepared[index][1] for index in japanese]))) if japanese else {}
        grouped: dict[str, list[int]] = {}
        for index, (code, source) in enumerate(prepared):
            tag = TAGS.get(code)
            if source and tag:
                grouped.setdefault(tag, []).append(index)
        other: dict[int, str] = {}
        if grouped:
            model = _model()
            for tag, indexes in grouped.items():
                translated = model.translate(tag, [prepared[index][1] for index in indexes])
                other.update(zip(indexes, translated))
    output = []
    for index, (code, source) in enumerate(prepared):
        if not source:
            output.append("")
        elif code == "en":
            output.append(source)
        elif code == "ja":
            output.append(japanese_out.get(index, ""))
        else:
            output.append(other.get(index, ""))
    return output
