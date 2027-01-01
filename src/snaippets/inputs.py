"""Find recordings and their transcripts, and report every problem before any model loads."""

import unicodedata
from dataclasses import dataclass
from pathlib import Path

import av
import soundfile as sf

from snaippets.text import tokenize

SUPPORTED = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".aif",
    ".aiff",
    ".aifc",
    ".au",
    ".caf",
    ".w64",
    ".rf64",
}
UNSUPPORTED = {".m4a", ".mp4", ".aac", ".webm", ".wma", ".mov", ".mkv", ".amr", ".3gp"}


@dataclass(frozen=True)
class Recording:
    id: str  # relative path without extension, "/" separators
    reference: str
    audio: Path


class InputError(Exception):
    """The input cannot be used. Contains every problem found, not only the first."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


def load_recordings(audio: Path, transcripts: Path) -> tuple[list[Recording], int]:
    """Return the recordings sorted by ID, and the number of transcripts without a recording."""
    missing = [f"{folder}: folder does not exist" for folder in (audio, transcripts) if not folder.is_dir()]
    if missing:
        raise InputError(missing)

    problems: list[str] = []
    files: dict[str, list[Path]] = {}
    for path in _visible_files(audio):
        extension = path.suffix.lower()
        if extension in SUPPORTED:
            files.setdefault(_id(path, audio), []).append(path)
        elif extension in UNSUPPORTED:
            problems.append(f"{path}: {extension} files are not supported, convert the file to WAV or FLAC")
    if not files and not problems:
        problems.append(f"{audio}: no audio files found")

    texts = {
        _id(path, transcripts): path for path in _visible_files(transcripts) if path.suffix.lower() == ".txt"
    }

    recordings = []
    for id, paths in sorted(files.items()):
        if len(paths) > 1:
            names = ", ".join(path.name for path in paths)
            problems.append(f"{id}: more than one audio file with this name ({names})")
            continue
        audio_problem = _check_audio(paths[0])
        if audio_problem:
            problems.append(audio_problem)
        if id not in texts:
            problems.append(f"{paths[0]}: no transcript, expected {transcripts / id}.txt")
            continue
        try:
            reference = texts[id].read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            problems.append(f"{texts[id]}: not a valid UTF-8 text file")
            continue
        if not tokenize(reference.split()):
            problems.append(f"{texts[id]}: the transcript contains no words")
            continue
        recordings.append(Recording(id, reference, paths[0]))

    if problems:
        raise InputError(problems)
    return recordings, len(texts.keys() - files.keys())


def _visible_files(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(folder).parts)
    )


def _id(path: Path, folder: Path) -> str:
    # Accents can be stored as one or two characters. Both mean the same name.
    return unicodedata.normalize("NFC", path.relative_to(folder).with_suffix("").as_posix())


def _check_audio(path: Path) -> str | None:
    try:
        with sf.SoundFile(path) as file:
            frames, seconds, seekable = file.frames, file.frames / file.samplerate, file.seekable()
    except (sf.LibsndfileError, OSError) as error:
        return f"{path}: cannot be read as audio ({error})"
    if frames == 0:
        return f"{path}: contains no audio"
    if not seekable:
        return f"{path}: this audio format is not supported, convert the file to WAV or FLAC"
    if path.suffix.lower() == ".mp3" and _mp3_seconds(path) > seconds + 0.5:
        return f"{path}: the length stored in this MP3 is wrong or missing, convert the file to WAV or FLAC"
    return None


def _mp3_seconds(path: Path) -> float:
    """Add up the length of all packets. Without a header, libsndfile only estimates it and stops there."""
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        return float(
            sum(packet.duration or 0 for packet in container.demux(stream)) * (stream.time_base or 0)
        )
