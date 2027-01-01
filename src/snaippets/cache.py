"""Transcribe a file, or return the stored transcript if audio and recogniser are unchanged."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from snaippets.audio import SequentialFile
from snaippets.recogniser import Recogniser, Samples, Transcript, Word

FORMAT = 2  # increase when the content of an entry changes, or the samples given to the recogniser


def transcribe_cached(path: Path, recogniser: Recogniser, cache_dir: Path | None) -> tuple[Transcript, bool]:
    """Return the transcript, and whether it came from the cache. Without cache_dir, nothing is stored."""
    if cache_dir is None:
        return _single_words(recogniser.transcribe(*_read_mono(path))), False

    entry = cache_dir / f"{_key(path, recogniser)}.json"
    stored = _load(entry)
    if stored is not None:
        return stored, True
    transcript = _single_words(recogniser.transcribe(*_read_mono(path)))
    _store(entry, transcript)
    return transcript, False


def _key(path: Path, recogniser: Recogniser) -> str:
    with path.open("rb") as file:
        audio = hashlib.file_digest(file, "sha256").hexdigest()
    content = {"format": FORMAT, "audio": audio, "recogniser": dict(recogniser.identity)}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _read_mono(path: Path) -> tuple[Samples, int]:
    # Averaging minute by minute avoids holding every channel of a long recording in memory. Reading until
    # nothing is left matters for MP3: the length in the header can be an estimate.
    blocks = []
    try:
        with SequentialFile(path) as file:
            while len(block := file.read_block("float32")):
                blocks.append(block.mean(axis=1))
            return np.concatenate(blocks), file.samplerate
    except sf.LibsndfileError as error:
        raise OSError(f"{path}: the audio cannot be decoded ({error})") from error


def _single_words(transcript: Transcript) -> Transcript:
    """Divide entries such as "New York", which a custom recogniser may return, and drop empty ones."""
    words: list[Word] = []
    for word in transcript.words:
        parts = word.text.split()
        step = (word.end - word.start) / max(len(parts), 1)
        for n, part in enumerate(parts):
            start, end = (
                word.start + n * step,
                word.start + (n + 1) * step if n + 1 < len(parts) else word.end,
            )
            words.append(Word(part, start, end, word.probability))
    return Transcript(transcript.text, tuple(words))


def _load(entry: Path) -> Transcript | None:
    try:
        content = json.loads(entry.read_text(encoding="utf-8"))
        return Transcript(content["text"], tuple(Word(**word) for word in content["words"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _store(entry: Path, transcript: Transcript) -> None:
    # Renaming a finished file means that an interrupted run never leaves a partial entry.
    entry.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=entry.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(asdict(transcript), file, ensure_ascii=False)
        os.replace(name, entry)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
