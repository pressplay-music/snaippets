"""Connect all steps: check the input, transcribe, compare, extract and report."""

import math
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable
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

    cache_hits = 0

    def transcribe(model: Recogniser, purpose: str) -> list[Transcript]:
        nonlocal cache_hits
        transcripts = []
        for number, recording in enumerate(recordings, start=1):
            minutes = durations[recording.id] / 60
            progress(f"{purpose} [{number}/{len(recordings)}] {recording.id} ({minutes:.1f} min)")
            transcript, hit = transcribe_cached(recording.audio, model, cache_dir)
            cache_hits += hit
            transcripts.append(transcript)
        return transcripts

    durations = {recording.id: sf.info(recording.audio).duration for recording in recordings}
    results = list(zip(recordings, transcribe(recogniser, "Transcribing"), strict=True))
    clock.stop("transcribe")

    comparisons = {
        recording.id: compare(recording.reference, transcript, ignore_stutters)
        for recording, transcript in results
    }
    rates = {id: error_rates([comparison]) for id, comparison in comparisons.items()}
    sentences = {recording.id: len(split_sentences(recording.reference)) for recording in recordings}
    warnings = _warnings(rates, sentences)
    for warning in warnings:
        progress(f"Warning: {warning}")
    clock.stop("compare")

    remaining = comparisons
    excluded: list[dict[str, Any]] | None = None
    if checker is not None:
        remaining, excluded = {}, []
        for (recording, transcript), second in zip(results, transcribe(checker, "Checking"), strict=True):
            first = comparisons[recording.id]
            shared = shared_errors(first, compare(recording.reference, second, ignore_stutters))
            remaining[recording.id] = without(first, shared)
            only_shared = without(first, set(range(len(first.errors))) - shared)
            excluded += _describe_errors(recording, only_shared, transcript, durations[recording.id])
        clock.stop("check_reference")

    planned: list[tuple[Recording, list[Snippet]]] = []
    skipped: list[Skipped] = []
    count = 0
    for recording, transcript in results:
        snippets, without_position = plan_snippets(
            recording,
            remaining[recording.id],
            transcript,
            durations[recording.id],
            padding=padding,
            max_length=max_length,
            first_number=count + 1,
        )
        planned.append((recording, snippets))
        skipped += without_position
        count += len(snippets)

    # Everything is written to a temporary folder first, so that a failure never leaves half a report.
    progress(f"Writing {_plural(count, 'snippet')}")
    partial = out.with_name(f".{out.name}.partial-{os.getpid()}")
    partial.mkdir(parents=True)
    try:
        for recording, snippets in planned:
            cut(recording.audio, snippets, partial / "snippets")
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
            "sentences": sum(sentences.values()),
            **_describe_rates(comparisons),
            "uncounted": sum(comparison.uncounted for comparison in comparisons.values()),
            "snippets": count,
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
        write_report(
            partial, [s for _, snippets in planned for s in snippets], summary, sample_rates, excluded
        )
        if out.exists():
            out.rmdir()  # only succeeds if the folder is still empty
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return summary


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


def _describe_rates(comparisons: dict[str, Comparison]) -> dict[str, Any]:
    errors = Counter(error.type for comparison in comparisons.values() for error in comparison.errors)
    return {
        "error_rates": {
            "total": error_rates(comparisons.values()),
            "recordings": {id: error_rates([comparison]) for id, comparison in comparisons.items()},
        },
        "errors": {type: errors[type] for type in ERROR_TYPES},
    }


def _describe_errors(
    recording: Recording, comparison: Comparison, transcript: Transcript, duration: float
) -> list[dict[str, Any]]:
    located = locate_errors(recording, comparison, transcript, duration)
    return [
        {
            "recording": recording.id,
            "text": sentence,
            "type": error.type,
            "expected": error.expected,
            "heard_original": error.heard,
            "start": round(span.start, 3),
            "end": round(span.end, 3),
            "estimated": span.estimated,
        }
        for error, (sentence, span) in zip(comparison.errors, located, strict=True)
    ]


def _warnings(rates: dict[str, dict[str, float]], sentences: dict[str, int]) -> list[str]:
    warnings = [
        f"{id}: {rate['wer']:.0%} of the words differ. Check that the transcript belongs to this recording."
        for id, rate in rates.items()
        if rate["wer"] > SUSPICIOUS_ERROR_RATE
    ]
    single = sum(count == 1 for count in sentences.values())
    if single > len(sentences) / 2:
        warnings.append(
            f"{single} of {len(sentences)} transcripts contain only one sentence. Either these recordings "
            "are already snippets, or the transcripts have no punctuation."
        )
    return warnings


def _plural(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"
