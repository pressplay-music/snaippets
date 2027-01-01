"""Find recordings and their transcripts, and report every problem before any model loads."""

import re
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

SUPPORTED = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".opus",
    ".aif",
    ".aiff",
    ".aifc",
    ".au",
    ".caf",
    ".w64",
    ".rf64",
}
UNSUPPORTED = {".m4a", ".mp4", ".aac", ".webm", ".wma", ".mov", ".mkv", ".amr"}

BRACKETS = re.compile(r"[<\[][^>\]]*[>\]]")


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

    texts = {_id(path, transcripts): path for path in _visible_files(transcripts) if path.suffix == ".txt"}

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
        if not any(character.isalnum() for character in BRACKETS.sub("", reference)):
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
    return path.relative_to(folder).with_suffix("").as_posix()


def _check_audio(path: Path) -> str | None:
    try:
        info = sf.info(path)
    except (sf.LibsndfileError, OSError) as error:
        return f"{path}: cannot be read as audio ({error})"
    return None if info.frames > 0 else f"{path}: contains no audio"
