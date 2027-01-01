"""Compare recognised text with its reference, word by word. Needs no audio and no model."""

from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from snaippets.recogniser import Transcript
from snaippets.text import Token, align, bracket_gaps, split_sentences, tokenize, unify_spaces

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
    original = tokenize(words, split_sentences(reference))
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
    """Find missing words that are broken off ("tw- 2020") or repeated ("I, I will", "it's, it's good").

    If no copy of a repeated word was recognised, one copy still counts as missing.
    """
    found = {
        n
        for n, token in enumerate(ref)
        if matches[n] is None and words[token.last_word].rstrip(",.;:?!").endswith("-")
    }
    # A word can have several tokens: "it's" becomes "it is". Repetitions are searched among single tokens,
    # which finds "I, I'm", and among whole words, which finds "it's, it's".
    for units in ([range(n, n + 1) for n in range(len(ref))], _tokens_by_word(ref)):
        start = 0
        while start < len(units):
            texts = [ref[n].text for n in units[start]]
            end = start + 1
            while end < len(units) and [ref[n].text for n in units[end]] == texts:
                end += 1
            copies = range(units[start].start, units[end - 1].stop)
            missing = [n for n in copies if matches[n] is None]
            # As many tokens as one copy has must be recognised. Otherwise the rest is really missing.
            lacking = max(0, len(texts) - (len(copies) - len(missing)))
            found.update(missing[: len(missing) - lacking])
            start = end
    return found


def _tokens_by_word(ref: Sequence[Token]) -> list[range]:
    groups: list[range] = []
    for n, token in enumerate(ref):
        if groups and ref[n - 1].first_word == token.first_word:
            groups[-1] = range(groups[-1].start, n + 1)
        else:
            groups.append(range(n, n + 1))
    return groups
