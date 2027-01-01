"""Connect all steps: check the input, transcribe, compare, extract and report."""

import math
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import soundfile as sf

from snaippets.cache import transcribe_cached
from snaippets.compare import ERROR_TYPES, Comparison, compare, error_rates, shared_errors, without
from snaippets.inputs import InputError, Recording, load_recordings
from snaippets.recogniser import Recogniser, Transcript
from snaippets.report import write_report
from snaippets.snippets import Skipped, Snippet, cut, locate_errors, plan_snippets
from snaippets.text import split_sentences

SUSPICIOUS_ERROR_RATE = 0.6  # above this, recording and transcript probably do not belong together


@dataclass(frozen=True)
class _Result:
    """A recording, what was recognised in it, and how that differs from its reference."""

    recording: Recording
    duration: float
    transcript: Transcript
    comparison: Comparison


def run(
    audio: Path,
    transcripts: Path,
    out: Path,
    recogniser: Recogniser,
    *,
    checker: Recogniser | None = None,
    padding: float = 0.5,
    max_length: float = 30.0,
    ignore_stutters: bool = True,
    cache_dir: Path | None = None,
    progress: Callable[[str], None] = lambda message: None,
) -> dict[str, Any]:
    """Process all recordings, write the report to the folder out, and return its summary.

    With a checker, a second recogniser, errors that both make are excluded, because the reference is probably
    wrong there.
    Raises InputError before any transcription if the input or a setting cannot be used.
    """
    started = datetime.now(UTC).isoformat(timespec="seconds")
    clock = _Clock()
    out = out.resolve()
    _check_settings(padding, max_length)
    if checker is not None and checker.identity == recogniser.identity:
        raise InputError(["the reference cannot be checked with the same model, choose a different one"])
    _check_output(out, audio, transcripts)
    recordings, ignored = load_recordings(audio, transcripts)
    clock.stop("check")

    recognised, cache_hits = _transcribe(recordings, recogniser, cache_dir, "Transcribing", progress)
    clock.stop("transcribe")

    results = _compare(recordings, recognised, ignore_stutters)
    warnings = _warnings(results)
    for warning in warnings:
        progress(f"Warning: {warning}")
    clock.stop("compare")

    remaining, excluded = results, None
    if checker is not None:
        second, hits = _transcribe(recordings, checker, cache_dir, "Checking", progress)
        cache_hits += hits
        remaining, excluded = _exclude_shared(results, _compare(recordings, second, ignore_stutters))
        clock.stop("check_reference")

    snippets, skipped = _plan(remaining, padding, max_length)
    progress(f"Writing {_plural(len(snippets), 'snippet')}")
    with _complete_folder(out) as folder:
        for recording in recordings:
            cut(recording.audio, [s for s in snippets if s.recording_id == recording.id], folder / "snippets")
        clock.stop("extract")
        summary: dict[str, Any] = {
            "version": version("snaippets"),
            "started": started,
            "seconds": clock.seconds,
            "settings": {"padding": padding, "max_length": max_length, "ignore_stutters": ignore_stutters},
            "recogniser": dict(recogniser.identity),
            "cache_hits": cache_hits,
            "recordings": len(recordings),
            "ignored_transcripts": ignored,
            "sentences": sum(_sentences(result) for result in results),
            **_describe_rates(results),
            "uncounted": sum(result.comparison.uncounted for result in results),
            "snippets": len(snippets),
            "skipped": [{"recording": s.recording_id, "text": s.text, "reason": s.reason} for s in skipped],
            "warnings": warnings,
        }
        if checker is not None and excluded is not None:
            summary["reference_check"] = {
                "recogniser": dict(checker.identity),
                "excluded": len(excluded),
                **_describe_rates(remaining),
            }
        sample_rates = {recording.id: sf.info(recording.audio).samplerate for recording in recordings}
        write_report(folder, snippets, summary, sample_rates, excluded)
    return summary


def _transcribe(
    recordings: Sequence[Recording],
    recogniser: Recogniser,
    cache_dir: Path | None,
    purpose: str,
    progress: Callable[[str], None],
) -> tuple[list[Transcript], int]:
    """Return one transcript per recording, and how many came from the cache."""
    transcripts, hits = [], 0
    for number, recording in enumerate(recordings, start=1):
        minutes = sf.info(recording.audio).duration / 60
        progress(f"{purpose} [{number}/{len(recordings)}] {recording.id} ({minutes:.1f} min)")
        transcript, hit = transcribe_cached(recording.audio, recogniser, cache_dir)
        transcripts.append(transcript)
        hits += hit
    return transcripts, hits


def _compare(
    recordings: Sequence[Recording], transcripts: Sequence[Transcript], ignore_stutters: bool
) -> list[_Result]:
    return [
        _Result(
            recording,
            sf.info(recording.audio).duration,
            transcript,
            compare(recording.reference, transcript, ignore_stutters),
        )
        for recording, transcript in zip(recordings, transcripts, strict=True)
    ]


def _exclude_shared(
    results: Sequence[_Result], checked: Sequence[_Result]
) -> tuple[list[_Result], list[dict[str, Any]]]:
    """Return the results without the errors that both recognisers make, and a description of these errors."""
    remaining, excluded = [], []
    for result, second in zip(results, checked, strict=True):
        first = result.comparison
        shared = shared_errors(first, second.comparison)
        remaining.append(replace(result, comparison=without(first, shared)))
        only_shared = without(first, set(range(len(first.errors))) - shared)
        excluded += _describe_errors(replace(result, comparison=only_shared))
    return remaining, excluded


def _plan(
    results: Sequence[_Result], padding: float, max_length: float
) -> tuple[list[Snippet], list[Skipped]]:
    """Plan the snippets of all recordings, numbered continuously."""
    snippets: list[Snippet] = []
    skipped: list[Skipped] = []
    for result in results:
        planned, without_position = plan_snippets(
            result.recording,
            result.comparison,
            result.transcript,
            result.duration,
            padding=padding,
            max_length=max_length,
            first_number=len(snippets) + 1,
        )
        snippets += planned
        skipped += without_position
    return snippets, skipped


@contextmanager
def _complete_folder(out: Path) -> Iterator[Path]:
    """Provide a temporary folder and rename it at the end, so that a failure never leaves half a report."""
    partial = out.with_name(f".{out.name}.partial-{os.getpid()}")
    partial.mkdir(parents=True)
    try:
        yield partial
        if out.exists():
            out.rmdir()  # only succeeds if the folder is still empty
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


class _Clock:
    """Measure the duration of each step."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._last = time.perf_counter()

    def stop(self, step: str) -> None:
        now = time.perf_counter()
        self.seconds[step] = round(now - self._last, 2)
        self._last = now


def _check_settings(padding: float, max_length: float) -> None:
    if not (math.isfinite(padding) and padding >= 0):
        raise InputError([f"padding must be 0 or more seconds, not {padding}"])
    if not max_length > max(2 * padding, 1):
        raise InputError([f"max-length must be more than 1 second and twice the padding, not {max_length}"])


def _check_output(out: Path, audio: Path, transcripts: Path) -> None:
    if out.exists() and not out.is_dir():
        raise InputError([f"{out}: exists and is not a folder"])
    if out.is_dir() and any(out.iterdir()):
        raise InputError([f"{out}: the output folder is not empty, choose another one or delete it"])
    for folder in (audio, transcripts):
        if out.is_relative_to(folder.resolve()):
            raise InputError([f"{out}: the output folder must not be inside the input folder {folder}"])


def _describe_rates(results: Sequence[_Result]) -> dict[str, Any]:
    errors = Counter(error.type for result in results for error in result.comparison.errors)
    return {
        "error_rates": {
            "total": error_rates(result.comparison for result in results),
            "recordings": {result.recording.id: error_rates([result.comparison]) for result in results},
        },
        "errors": {type: errors[type] for type in ERROR_TYPES},
    }


def _describe_errors(result: _Result) -> list[dict[str, Any]]:
    located = locate_errors(result.recording, result.comparison, result.transcript, result.duration)
    return [
        {
            "recording": result.recording.id,
            "text": sentence,
            "type": error.type,
            "expected": error.expected,
            "heard_original": error.heard,
            "start": round(span.start, 3),
            "end": round(span.end, 3),
            "estimated": span.estimated,
        }
        for error, (sentence, span) in zip(result.comparison.errors, located, strict=True)
    ]


def _sentences(result: _Result) -> int:
    return len(split_sentences(result.recording.reference))


def _warnings(results: Sequence[_Result]) -> list[str]:
    rates = {result.recording.id: error_rates([result.comparison])["wer"] for result in results}
    warnings = [
        f"{id}: {rate:.0%} of the words differ. Check that the transcript belongs to this recording."
        for id, rate in rates.items()
        if rate > SUSPICIOUS_ERROR_RATE
    ]
    single = sum(_sentences(result) == 1 for result in results)
    if single > len(results) / 2:
        warnings.append(
            f"{single} of {len(results)} transcripts contain only one sentence. Either these recordings "
            "are already snippets, or the transcripts have no punctuation."
        )
    return warnings


def _plural(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"
