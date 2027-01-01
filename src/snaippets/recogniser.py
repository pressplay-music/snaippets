"""Speech-to-text backends. The rest of snaippets only knows the Recogniser protocol."""

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from snaippets.inputs import InputError

Samples = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Word:
    text: str
    start: float  # seconds from the start of the file
    end: float
    probability: float | None


@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple[Word, ...]


class Recogniser(Protocol):
    @property
    def identity(self) -> Mapping[str, Any]:
        """Everything that can change the result. Part of the cache key."""

    def transcribe(self, samples: Samples, sample_rate: int) -> Transcript:
        """Recognise mono audio at its original sample rate."""


class FasterWhisper:
    """Whisper through faster-whisper. The model is loaded on first use, and downloaded if necessary."""

    SAMPLE_RATE = 16000
    # A single temperature disables the random fallback. Without the previous text as context, one error
    # cannot influence later segments.
    OPTIONS: Mapping[str, Any] = {
        "language": "en",
        "beam_size": 1,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "word_timestamps": True,
        "vad_filter": False,
    }

    def __init__(self, model: str = "small.en") -> None:
        self.model = model
        self._loaded: Any = None

    @property
    def identity(self) -> Mapping[str, Any]:
        return {
            "backend": "faster-whisper",
            "faster-whisper": version("faster-whisper"),
            "ctranslate2": version("ctranslate2"),
            "model": self.model,
            "device": "auto",
            "compute_type": "default",
            **self.OPTIONS,
            **self._local_files(),
        }

    def _local_files(self) -> dict[str, Any]:
        """Describe the files of a local model, so that a model replaced in the same folder is noticed."""
        folder = Path(self.model)
        if not folder.is_dir():
            return {}
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        return {"files": [(str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns) for f in files]}

    def transcribe(self, samples: Samples, sample_rate: int) -> Transcript:
        import soxr

        if self._loaded is None:
            import ctranslate2
            from faster_whisper import WhisperModel

            ctranslate2.set_log_level(logging.ERROR)  # hide hints about hardware and number formats
            try:
                self._loaded = WhisperModel(self.model, device="auto", compute_type="default")
            except ValueError as error:
                raise InputError([f"model {self.model}: {error}"]) from error
        if sample_rate != self.SAMPLE_RATE:
            samples = soxr.resample(samples, sample_rate, self.SAMPLE_RATE)
        segments, _ = self._loaded.transcribe(samples, **self.OPTIONS)
        words = join_pieces(
            Word(word.word, float(word.start), float(word.end), float(word.probability))
            for segment in segments
            for word in segment.words or ()
        )
        return Transcript(" ".join(word.text for word in words), words)


def join_pieces(pieces: Iterable[Word]) -> tuple[Word, ...]:
    """Join pieces that do not start with a space to the word before, so " $47" and ".2" become "$47.2"."""
    words: list[Word] = []
    for piece in pieces:
        text = piece.text.strip()
        if not text:
            continue
        if words and not piece.text[0].isspace():
            last = words[-1]
            known = [p for p in (last.probability, piece.probability) if p is not None]
            words[-1] = Word(last.text + text, last.start, piece.end, min(known, default=None))
        else:
            words.append(replace(piece, text=text))
    return tuple(words)
