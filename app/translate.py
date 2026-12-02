"""Japanese to English on this machine: a Marian encoder-decoder exported to
ONNX, decoded with a batched beam search written in numpy."""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import sentencepiece

from app.models import ROOT, SOURCES, model_file, open_session

BEAMS = 4
BATCH = 16
_SENTENCE_END = re.compile(r"(?<=[。！？!?])(?![。！？!?」』）)])")
_DIGITS = re.compile(r"\d+")
_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


class Marian:
    """Translates a whole page of sentences in one pass. The encoder runs once
    per batch, and the decoder keeps its attention state between steps, so
    each step reads one new token per hypothesis."""

    def __init__(
        self,
        directory: Path | None = None,
        encoder: str = "onnx/encoder_model_quantized.onnx",
        decoder: str = "onnx/decoder_model_quantized.onnx",
        decoder_with_past: str | None = "onnx/decoder_with_past_model_quantized.onnx",
    ):
        if directory is None:
            for file in SOURCES["translator"].files:
                model_file("translator", file)
            directory = ROOT / "translator"
        self.encoder = open_session(directory / encoder)
        self.decoder = open_session(directory / decoder)
        self.source = sentencepiece.SentencePieceProcessor(model_file=str(directory / "source.spm"))
        self.target = sentencepiece.SentencePieceProcessor(model_file=str(directory / "target.spm"))
        self.vocab: dict[str, int] = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.pieces = {index: piece for piece, index in self.vocab.items()}
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.eos = config["eos_token_id"]
        self.pad = config["pad_token_id"]
        self.start = config["decoder_start_token_id"]
        self.unknown = self.vocab.get("<unk>", self.pad)
        self.blocked = [ids[0] for ids in config.get("bad_words_ids") or []]

        outputs = [item.name for item in self.decoder.get_outputs()]
        self.state_names = [name for name in outputs if name.startswith("present.")]
        self.step = None
        if decoder_with_past and self.state_names and (directory / decoder_with_past).exists():
            self.step = open_session(directory / decoder_with_past)
            self.step_outputs = [item.name for item in self.step.get_outputs() if item.name.startswith("present.")]

    def translate(self, text: str) -> str:
        return self.translate_many([text])[0]

    def translate_many(self, texts: list[str], batch: int = BATCH) -> list[str]:
        encoded = [[self.vocab.get(piece, self.unknown) for piece in self.source.encode(text, out_type=str)][:200] + [self.eos] for text in texts]
        order = sorted(range(len(texts)), key=lambda index: len(encoded[index]))
        output = [""] * len(texts)
        for start in range(0, len(order), batch):
            group = order[start : start + batch]
            for index, tokens in zip(group, self._decode([encoded[index] for index in group])):
                pieces = [self.pieces[token] for token in tokens[1:] if token not in (self.eos, self.pad)]
                output[index] = self.target.decode(pieces).strip()
        return output

    def _best_tokens(self, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The BEAMS likeliest next tokens of every row and their log
        probabilities."""
        logits[:, self.blocked] = -1e9
        tokens = np.argpartition(logits, -BEAMS, axis=1)[:, -BEAMS:]
        peak = logits.max(axis=1, keepdims=True)
        total = peak.astype(np.float64) + np.log(np.exp(logits - peak).sum(axis=1, keepdims=True, dtype=np.float64))
        return tokens, np.take_along_axis(logits, tokens, axis=1).astype(np.float64) - total

    def _decode(self, encoded: list[list[int]]) -> list[list[int]]:
        """Beam search over several sentences at once. Each sentence keeps its
        own beams and finished hypotheses; a row of the decoder batch is one
        live beam of one sentence."""
        count = len(encoded)
        width = max(len(ids) for ids in encoded)
        source = np.full((count, width), self.pad, dtype=np.int64)
        mask = np.zeros((count, width), dtype=np.int64)
        for row, ids in enumerate(encoded):
            source[row, : len(ids)] = ids
            mask[row, : len(ids)] = 1
        hidden = self.encoder.run(None, {"input_ids": source, "attention_mask": mask})[0]
        limits = [int(len(ids) * 2.5) + 12 for ids in encoded]

        beams: list[list[tuple[float, list[int]]]] = [[(0.0, [self.start])] for _ in encoded]
        finished: list[list[tuple[float, list[int]]]] = [[] for _ in encoded]
        # One decoder row per live beam: (sentence, beam within the sentence).
        rows = [(sentence, 0) for sentence in range(count)]
        owner = np.arange(count)
        own_state: dict[str, np.ndarray] = {}
        cross_state: dict[str, np.ndarray] = {}

        for step in range(max(limits)):
            if step == 0 or self.step is None:
                feed = {
                    "input_ids": np.array([beams[sentence][beam][1] for sentence, beam in rows], dtype=np.int64),
                    "encoder_hidden_states": hidden[owner],
                    "encoder_attention_mask": mask[owner],
                }
                result = self.decoder.run(["logits"] + (self.state_names if self.step is not None else []), feed)
                for name, value in zip(self.state_names, result[1:]):
                    (cross_state if ".encoder." in name else own_state)[name.replace("present.", "past_key_values.")] = value
            else:
                feed = {
                    "input_ids": np.array([[beams[sentence][beam][1][-1]] for sentence, beam in rows], dtype=np.int64),
                    "encoder_attention_mask": mask[owner],
                    **own_state,
                    **cross_state,
                }
                result = self.step.run(["logits"] + self.step_outputs, feed)
                own_state = {name.replace("present.", "past_key_values."): value for name, value in zip(self.step_outputs, result[1:])}
            best, log_probs = self._best_tokens(result[0][:, -1, :])

            candidates: list[list[tuple[float, list[int], int]]] = [[] for _ in encoded]
            for row, (sentence, beam) in enumerate(rows):
                score, tokens = beams[sentence][beam]
                for token, gain in zip(best[row].tolist(), log_probs[row].tolist()):
                    candidates[sentence].append((score + gain, tokens + [token], row))

            parents: list[int] = []
            next_rows: list[tuple[int, int]] = []
            for sentence in range(count):
                if not candidates[sentence]:
                    continue
                candidates[sentence].sort(key=lambda item: item[0], reverse=True)
                alive: list[tuple[float, list[int]]] = []
                alive_parents: list[int] = []
                for score, tokens, row in candidates[sentence]:
                    if tokens[-1] == self.eos:
                        finished[sentence].append((score / len(tokens), tokens))
                    else:
                        alive.append((score, tokens))
                        alive_parents.append(row)
                    if len(alive) + len(finished[sentence]) >= BEAMS:
                        break
                beams[sentence] = alive
                if not alive or len(finished[sentence]) >= BEAMS or step + 1 >= limits[sentence]:
                    continue
                next_rows.extend((sentence, beam) for beam in range(len(alive)))
                parents.extend(alive_parents)
            if not next_rows:
                break
            rows = next_rows
            if self.step is not None:
                chosen = np.array(parents)
                own_state = {name: value[chosen] for name, value in own_state.items()}
                next_owner = owner[chosen]
                if len(next_owner) != len(owner) or (next_owner != owner).any():
                    cross_state = {name: value[chosen] for name, value in cross_state.items()}
                owner = next_owner
            else:
                owner = np.array([sentence for sentence, _ in rows])

        chosen_tokens = []
        for sentence in range(count):
            done = finished[sentence] or [(score / len(tokens), tokens) for score, tokens in beams[sentence]]
            chosen_tokens.append(max(done, key=lambda pair: pair[0])[1])
        return chosen_tokens


@lru_cache(maxsize=1)
def _model() -> Marian:
    return Marian()


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part.strip()]


_SENTENCES: dict[str, str] = {}
_SENTENCES_LOCK = threading.Lock()
_SENTENCES_KEPT = 8192


def translate_sentences(sentences: list[str]) -> list[str]:
    """Translate sentences together; ones seen before come from memory."""
    with _SENTENCES_LOCK:
        known = {sentence: _SENTENCES[sentence] for sentence in sentences if sentence in _SENTENCES}
    fresh = list(dict.fromkeys(sentence for sentence in sentences if sentence not in known))
    if fresh:
        for sentence, output in zip(fresh, _model().translate_many(fresh)):
            known[sentence] = output
        with _SENTENCES_LOCK:
            if len(_SENTENCES) + len(fresh) > _SENTENCES_KEPT:
                _SENTENCES.clear()
            _SENTENCES.update((sentence, known[sentence]) for sentence in fresh)
    return [known[sentence] for sentence in sentences]


def translate_sentence(text: str) -> str:
    return translate_sentences([text])[0]


def clear_cache() -> None:
    with _SENTENCES_LOCK:
        _SENTENCES.clear()


def keep_numbers(source: str, output: str) -> str:
    """A translator may alter a digit. When the output holds a number the
    source does not, and the source holds one of the same length that the
    output lacks, the source number is put back."""
    wanted = Counter(_DIGITS.findall(source))
    got = Counter(_DIGITS.findall(output))
    missing = list((wanted - got).elements())
    for wrong in (got - wanted).elements():
        match = next((number for number in missing if len(number) == len(wrong)), None)
        if match is not None:
            missing.remove(match)
            output = re.sub(rf"(?<!\d){wrong}(?!\d)", match, output, count=1)
    return output


def has_japanese(text: str) -> bool:
    return bool(_JAPANESE.search(text))


def translate_texts(texts: list[str]) -> list[str]:
    """Translate blocks, every sentence of every block in one batch. Text
    with no Japanese in it (numbers, Latin names) passes through unchanged."""
    texts = [unicodedata.normalize("NFKC", text).strip() for text in texts]
    parts = [split_sentences(text) if has_japanese(text) else None for text in texts]
    flat = [sentence for sentences in parts if sentences for sentence in sentences]
    translated = dict(zip(flat, translate_sentences(flat)))
    return [text if sentences is None else " ".join(keep_numbers(sentence, translated[sentence]) for sentence in sentences) for text, sentences in zip(texts, parts)]


def translate_text(text: str) -> str:
    return translate_texts([text])[0]
