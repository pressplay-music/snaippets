"""Decide which part of a recording each sentence with an error covers, and write it to a file."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from snaippets.audio import SequentialFile
from snaippets.compare import Comparison, Error
from snaippets.inputs import Recording
from snaippets.recogniser import Transcript, Word
from snaippets.text import Token, split_sentences

MIN_SECONDS_PER_WORD = 0.1  # an unrecognised sentence with less room than this was probably never said

# Sample formats that are kept, with the type that holds their samples without rounding. Everything else, such
# as MP3, is decoded to float.
_LOSSLESS = {
    "PCM_U8": ("PCM_U8", "int16"),
    "PCM_S8": ("PCM_U8", "int16"),  # WAV has no signed 8-bit format
    "PCM_16": ("PCM_16", "int16"),
    "PCM_24": ("PCM_24", "int32"),
    "PCM_32": ("PCM_32", "int32"),
    "FLOAT": ("FLOAT", "float32"),
    "DOUBLE": ("DOUBLE", "float64"),
}

WordRange = tuple[int, int]  # first and last word


@dataclass(frozen=True)
class Span:
    start: float  # seconds from the start of the recording
    end: float
    estimated: bool = False  # True if the word was not recognised


@dataclass(frozen=True)
class LocatedError:
    error: Error
    span: Span
    text_words: WordRange | None  # position in Snippet.text; None for invented words
    heard_words: WordRange | None  # position in Snippet.heard; None for missing words


@dataclass(frozen=True)
class Snippet:
    id: str
    recording_id: str
    text: str
    heard: str
    start: float
    end: float
    errors: tuple[LocatedError, ...]


@dataclass(frozen=True)
class Skipped:
    recording_id: str
    text: str
    reason: str


@dataclass(frozen=True)
class _Part:
    """A sentence, or a piece of a long one: a range of reference tokens and of reference words."""

    tokens: range
    first_word: int
    last_word: int


def plan_snippets(
    recording: Recording,
    comparison: Comparison,
    transcript: Transcript,
    duration: float,
    padding: float = 0.5,
    max_length: float = 30.0,
    first_number: int = 1,
) -> tuple[list[Snippet], list[Skipped]]:
    """Return one snippet per sentence with an error."""
    heard_spans = _heard_spans(comparison.hyp, transcript.words, duration)
    spans = _reference_spans(comparison.matches, heard_spans, duration)

    # Every error belongs to one reference token. Invented words extend the range of the token they belong to,
    # so that a word invented during a pause lies inside the snippet that reports it.
    errors: dict[int, list[Error]] = {}
    extended = list(spans)
    for error in comparison.errors:
        owner = error.ref_index
        if error.hyp_index is not None and error.type == "invented":
            span = heard_spans[error.hyp_index]
            owner = _closer_token(error.ref_index, span, spans)
            old = extended[owner]
            extended[owner] = Span(min(old.start, span.start), max(old.end, span.end))
        errors.setdefault(owner, []).append(error)

    parts = list(_parts(recording.reference, comparison.ref, extended, max_length - 2 * padding))
    snippets: list[Snippet] = []
    skipped: list[Skipped] = []
    words = recording.reference.split()
    for number, part in enumerate(parts):
        found = [error for token in part.tokens for error in errors.get(token, ())]
        if not found:
            continue
        text = " ".join(words[part.first_word : part.last_word + 1])
        start, end = extended[part.tokens[0]].start, extended[part.tokens[-1]].end
        recognised = [comparison.matches[token] for token in part.tokens] + [
            error.hyp_index for error in found
        ]
        heard = [comparison.hyp[token] for token in recognised if token is not None]
        if not heard and end - start < MIN_SECONDS_PER_WORD * len(part.tokens):
            skipped.append(Skipped(recording.id, text, "no_position"))
            continue

        previous_end = extended[parts[number - 1].tokens[-1]].end if number > 0 else None
        next_start = extended[parts[number + 1].tokens[0]].start if number + 1 < len(parts) else None
        cut_start, cut_end = (
            _cut_before(start, previous_end, padding),
            _cut_after(end, next_start, padding, duration),
        )
        if cut_end - cut_start < MIN_SECONDS_PER_WORD:
            skipped.append(Skipped(recording.id, text, "no_position"))
            continue
        first_heard = min((token.first_word for token in heard), default=0)
        last_heard = max((token.last_word for token in heard), default=-1)
        snippets.append(
            Snippet(
                id=f"{first_number + len(snippets):04d}",
                recording_id=recording.id,
                text=text,
                heard=" ".join(word.text for word in transcript.words[first_heard : last_heard + 1]),
                start=cut_start,
                end=cut_end,
                errors=tuple(
                    _locate(error, comparison, spans, heard_spans, part.first_word, first_heard)
                    for error in found
                ),
            )
        )
    return snippets, skipped


def locate_errors(
    recording: Recording, comparison: Comparison, transcript: Transcript, duration: float
) -> list[tuple[str, Span]]:
    """Return the sentence and the time of every error."""
    heard_spans = _heard_spans(comparison.hyp, transcript.words, duration)
    spans = _reference_spans(comparison.matches, heard_spans, duration)
    sentences = split_sentences(recording.reference)
    located = []
    for error in comparison.errors:
        owner, span = error.ref_index, None
        if error.hyp_index is not None:
            span = heard_spans[error.hyp_index]
            if error.type == "invented":
                owner = _closer_token(error.ref_index, span, spans)
        word = comparison.ref[owner].first_word
        sentence = next(sentence.text for sentence in sentences if word <= sentence.last_word)
        located.append((sentence, span or spans[owner]))
    return located


def file_name(snippet: Snippet) -> str:
    return f"{snippet.id}_original.wav"


def cut(source: Path, snippets: Sequence[Snippet], folder: Path) -> None:
    """Write every snippet of one recording as a WAV file, with unchanged samples and all channels."""
    folder.mkdir(parents=True, exist_ok=True)
    with SequentialFile(source) as file:
        rate = file.samplerate
        subtype, dtype = _LOSSLESS.get(file.subtype, ("FLOAT", "float32"))
        pieces = {snippet: [np.empty((0, file.channels), dtype)] for snippet in snippets}
        position = 0
        while pieces:
            block = file.read_block(dtype)
            for snippet in list(pieces):
                first, last = round(snippet.start * rate), round(snippet.end * rate)
                part = block[max(first - position, 0) : max(last - position, 0)]
                pieces[snippet].append(part.copy())  # a copy, so that the block can be released
                if last <= position + len(block) or len(block) == 0:  # complete, or the recording ended
                    samples = np.concatenate(pieces.pop(snippet))
                    sf.write(folder / file_name(snippet), samples, rate, subtype=subtype, format="WAV")
            position += len(block)


def _heard_spans(tokens: Sequence[Token], words: Sequence[Word], duration: float) -> list[Span]:
    """Return the time of every recognised token, corrected so that times never run backwards or overlap."""
    starts: list[float] = []
    for word in words:
        starts.append(min(max(word.start, starts[-1] if starts else 0.0), duration))
    limits = [*starts[1:], duration]
    ends = [
        min(max(word.end, start), limit) for word, start, limit in zip(words, starts, limits, strict=False)
    ]
    return [Span(starts[token.first_word], ends[token.last_word]) for token in tokens]


def _reference_spans(matches: Sequence[int | None], heard: Sequence[Span], duration: float) -> list[Span]:
    """Return the time of every reference token. Missing ones divide the gap around them evenly."""
    spans: list[Span] = []
    while len(spans) < len(matches):
        match = matches[len(spans)]
        if match is not None:
            spans.append(heard[match])
            continue
        end = len(spans)
        while end < len(matches) and matches[end] is None:
            end += 1
        following = matches[end] if end < len(matches) else None
        gap_start = spans[-1].end if spans else 0.0
        gap_end = max(gap_start, duration if following is None else heard[following].start)
        count = end - len(spans)
        step = (gap_end - gap_start) / count
        spans += [
            Span(gap_start + n * step, gap_start + (n + 1) * step, estimated=True) for n in range(count)
        ]
    return spans


def _closer_token(ref_index: int, span: Span, spans: Sequence[Span]) -> int:
    """Return the reference token before or after an invented word, whichever is closer in time."""
    if ref_index == 0:
        return 0
    if ref_index == len(spans):
        return ref_index - 1
    before = span.start - spans[ref_index - 1].end
    after = spans[ref_index].start - span.end
    return ref_index if after < before else ref_index - 1


def _parts(reference: str, tokens: Sequence[Token], spans: Sequence[Span], limit: float) -> Iterator[_Part]:
    """Yield all sentences in order, with sentences longer than the limit divided."""
    position = 0
    for sentence in split_sentences(reference):
        first = position
        while position < len(tokens) and tokens[position].first_word <= sentence.last_word:
            position += 1
        if first == position:  # nothing but a bracketed passage
            continue
        pieces = _divide(range(first, position), tokens, spans, limit)
        starts = [sentence.first_word, *(tokens[piece[0]].first_word for piece in pieces[1:])]
        ends = [*(start - 1 for start in starts[1:]), sentence.last_word]
        for piece, start, end in zip(pieces, starts, ends, strict=True):
            yield _Part(piece, start, end)


def _divide(whole: range, tokens: Sequence[Token], spans: Sequence[Span], limit: float) -> list[range]:
    """Divide at the longest pause until every piece is short enough, or a single word."""
    finished: list[range] = []
    waiting = [whole]
    while waiting:
        piece = waiting.pop()
        start, end = spans[piece[0]].start, spans[piece[-1]].end
        # Two tokens of one written word, such as "won't", cannot be separated.
        places = [n for n in piece[1:] if tokens[n].first_word > tokens[n - 1].last_word]
        if end - start <= limit or not places:
            finished.append(piece)
            continue
        middle = (start + end) / 2
        # Equal pauses, usually none at all, are decided by the distance to the middle.
        place = max(
            places,
            key=lambda n: (round(spans[n].start - spans[n - 1].end, 3), -abs(spans[n].start - middle)),
        )
        waiting += [range(place, piece.stop), range(piece.start, place)]
    return finished


def _cut_before(start: float, previous_end: float | None, padding: float) -> float:
    earliest = 0.0 if previous_end is None else (previous_end + start) / 2
    return min(start, max(start - padding, earliest))


def _cut_after(end: float, next_start: float | None, padding: float, duration: float) -> float:
    latest = duration if next_start is None else (end + next_start) / 2
    return max(end, min(end + padding, latest))


def _locate(
    error: Error,
    comparison: Comparison,
    spans: Sequence[Span],
    heard_spans: Sequence[Span],
    first_word: int,
    first_heard: int,
) -> LocatedError:
    text_words = heard_words = None
    if error.type != "invented":
        token = comparison.ref[error.ref_index]
        text_words = (token.first_word - first_word, token.last_word - first_word)
        span = spans[error.ref_index]
    if error.hyp_index is not None:
        token = comparison.hyp[error.hyp_index]
        heard_words = (token.first_word - first_heard, token.last_word - first_heard)
        span = heard_spans[error.hyp_index]
    return LocatedError(error, span, text_words, heard_words)
