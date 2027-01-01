"""Compare recognised text with its reference, word by word. Needs no audio and no model."""

from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from snaippets.recogniser import Transcript
from snaippets.text import Token, align, bracket_gaps, tokenize, unify_spaces

ErrorType = Literal["replaced", "missing", "invented"]
ERROR_TYPES: tuple[ErrorType, ...] = ("replaced", "missing", "invented")


@dataclass(frozen=True)
class Error:
    type: ErrorType
    expected: str | None  # None for invented words
    heard: str | None  # None for missing words
    ref_index: int  # reference token; for invented words, the token they were inserted before
    hyp_index: int | None  # recognised token; None for missing words


@dataclass(frozen=True)
class Comparison:
    ref: tuple[Token, ...]
    hyp: tuple[Token, ...]
    matches: tuple[int | None, ...]  # for each reference token, the recognised token at its place
    errors: tuple[Error, ...]
    uncounted: int  # stutters, and speech at passages without a reliable reference
    counted_words: int


def compare(reference: str, transcript: Transcript, ignore_stutters: bool = True) -> Comparison:
    words = reference.split()
    original = tokenize(words)
    ref, hyp = unify_spaces(original, tokenize([word.text for word in transcript.words]))
    gaps = bracket_gaps(words, ref)

    matches: list[int | None] = [None] * len(ref)
    errors: list[Error] = []
    speech_at_brackets = 0
    for chunk in align([token.text for token in ref], [token.text for token in hyp]):
        r, h = chunk.ref_start_idx, chunk.hyp_start_idx
        if chunk.type == "insert":
            if r in gaps:
                speech_at_brackets += chunk.hyp_end_idx - h
            else:
                errors += [Error("invented", None, hyp[n].text, r, n) for n in range(h, chunk.hyp_end_idx)]
        elif chunk.type == "delete":
            errors += [Error("missing", ref[n].text, None, n, None) for n in range(r, chunk.ref_end_idx)]
        else:
            for offset in range(chunk.ref_end_idx - r):
                matches[r + offset] = h + offset
                if chunk.type == "substitute":
                    expected, heard = ref[r + offset].text, hyp[h + offset].text
                    errors.append(Error("replaced", expected, heard, r + offset, h + offset))

    stutters = _stutters(words, ref, matches) if ignore_stutters else set()
    counted = tuple(e for e in errors if e.type != "missing" or e.ref_index not in stutters)
    return Comparison(
        ref=tuple(ref),
        hyp=tuple(hyp),
        matches=tuple(matches),
        errors=counted,
        uncounted=speech_at_brackets + len(errors) - len(counted),
        counted_words=len(original) - len(stutters),
    )


def error_rates(comparisons: Iterable[Comparison]) -> dict[str, float]:
    """Return the word error rate and the rate of each error type over all recordings together."""
    comparisons = list(comparisons)
    words = sum(comparison.counted_words for comparison in comparisons)
    found = [error.type for comparison in comparisons for error in comparison.errors]
    rates: dict[str, float] = {type: found.count(type) / words if words else 0.0 for type in ERROR_TYPES}
    return {"wer": len(found) / words if words else 0.0, **rates}


def shared_errors(first: Comparison, second: Comparison) -> set[int]:
    """Return the positions in first.errors of the errors that the second model made as well.

    If two models hear the same word at the same place, the reference is probably wrong there.
    """
    available = Counter(_place(second, error) for error in second.errors)
    shared = set()
    for position, error in enumerate(first.errors):
        place = _place(first, error)
        if available[place] > 0:
            available[place] -= 1
            shared.add(position)
    return shared


def without(comparison: Comparison, positions: Collection[int]) -> Comparison:
    """Return the comparison without the errors at these positions."""
    return replace(comparison, errors=tuple(e for n, e in enumerate(comparison.errors) if n not in positions))


def _place(comparison: Comparison, error: Error) -> tuple[int | None, str | None, str | None]:
    """Identify an error by its word in the reference, because token numbers can differ between two models."""
    is_last = error.ref_index == len(comparison.ref)
    word = None if is_last else comparison.ref[error.ref_index].first_word
    return word, error.expected, error.heard


def _stutters(words: Sequence[str], ref: Sequence[Token], matches: Sequence[int | None]) -> set[int]:
    """Find missing words that are broken off ("tw- 2020") or repeated ("I, I will").

    If no copy of a repeated word was recognised, the last copy still counts as missing.
    """
    found = set()
    start = 0
    while start < len(ref):
        end = start + 1
        while end < len(ref) and ref[end].text == ref[start].text:
            end += 1
        copies = range(start, end)
        missing = [n for n in copies if matches[n] is None]
        found.update(missing if len(missing) < len(copies) else missing[:-1])
        found.update(n for n in missing if words[ref[n].last_word].rstrip(",.;:?!").endswith("-"))
        start = end
    return found
