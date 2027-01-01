"""Split text into sentences, and into normalised tokens that remember the words they came from."""

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import jiwer
import sentencex
from whisper_normalizer.english import EnglishTextNormalizer

# Passages without a reliable reference, such as "<inaudible>" or "(laughs)". The normaliser removes them too.
# A bracket that is never closed ends at the next one, so that it cannot hide the text in between.
BRACKETS = re.compile(r"[<\[][^<>\[\]]*[>\]]|\([^()]+\)")

_BLANK_LINE = re.compile(r"\n\s*\n")
_SIGNS = str.maketrans("", "", "$€£¢%")
# compat="whisper" selects the rules published with Whisper, without the additional rules of the package.
_normalise = EnglishTextNormalizer(compat="whisper")


@dataclass(frozen=True)
class Token:
    text: str  # normalised
    first_word: int  # range of source words
    last_word: int


@dataclass(frozen=True)
class Sentence:
    index: int
    text: str  # as written
    first_word: int
    last_word: int


def split_sentences(reference: str) -> list[Sentence]:
    """Split at blank lines and after sentences. Word numbers refer to reference.split()."""
    starts = []
    position = 0
    for paragraph in _paragraphs(reference):
        for sentence in sentencex.segment("en", paragraph):
            starts.append(position)
            position += len(sentence)

    words: dict[int, list[int]] = {}
    for number, match in enumerate(re.finditer(r"\S+", reference)):
        words.setdefault(bisect_right(starts, match.start()), []).append(number)

    source = reference.split()
    return [
        Sentence(index, " ".join(source[numbers[0] : numbers[-1] + 1]), numbers[0], numbers[-1])
        for index, numbers in enumerate(words.values())
    ]


def _paragraphs(text: str) -> list[str]:
    """Cut the text after every blank line, without losing a character."""
    ends = [match.end() for match in _BLANK_LINE.finditer(text)]
    return [text[a:b] for a, b in zip([0, *ends], [*ends, len(text)], strict=True) if a < b]


def tokenize(words: Sequence[str], sentences: Sequence[Sentence] | None = None) -> list[Token]:
    """Normalise a text and link each token to its source words. No word may contain a space.

    Numbers can span several words, so words are normalised together, but only within a sentence: "in 2020.
    One thing" is not the number 2021.
    """
    text = " ".join(words)
    visible = _blank_brackets(text).split(" ")
    tokens: list[Token] = []
    for sentence in split_sentences(text) if sentences is None else sentences:
        tokens += _tokenize_range(visible, range(sentence.first_word, sentence.last_word + 1))
    return tokens


def _tokenize_range(words: Sequence[str], numbers: range) -> list[Token]:
    tokens = _clean(" ".join(words[number] for number in numbers))

    # Normalising each word separately shows its origin. The lists differ only where words were combined.
    separate: list[str] = []
    origin: list[int] = []
    for number in numbers:
        for token in _clean(words[number]):
            separate.append(token)
            origin.append(number)

    first: list[int] = []
    last: list[int] = []
    for equal, a1, a2, b1, b2 in _sections(tokens, separate):
        if equal:
            first += origin[b1:b2]
            last += origin[b1:b2]
        elif a1 < a2:  # combined words: every token of the section gets the whole range
            nearest = last[-1] if last else numbers[0]
            span = (origin[b1], origin[b2 - 1]) if b1 < b2 else (nearest, nearest)
            first += [span[0]] * (a2 - a1)
            last += [span[1]] * (a2 - a1)
        elif last:  # "five dollars" becomes "$5": "dollars" belongs to the number before it
            last[-1] = origin[b2 - 1]
    return [Token(*values) for values in zip(tokens, first, last, strict=True)]


def bracket_gaps(words: Sequence[str], tokens: Sequence[Token]) -> set[int]:
    """Return the positions of bracketed passages, each as the number of tokens before it."""
    text = " ".join(words)
    gaps = set()
    for match in BRACKETS.finditer(text):
        before = text[: match.start()]
        word = before.count(" ")
        attached = any(character.isalnum() for character in before.rpartition(" ")[2])
        gaps.add(sum(token.first_word < word + attached for token in tokens))
    return gaps


def unify_spaces(reference: Sequence[Token], other: Sequence[Token]) -> tuple[list[Token], list[Token]]:
    """Join tokens that have the same letters but different spaces, such as "cashflow" and "cash flow"."""
    joined: tuple[list[Token], list[Token]] = ([], [])
    for equal, a1, a2, b1, b2 in _sections([t.text for t in reference], [t.text for t in other]):
        a, b = reference[a1:a2], other[b1:b2]
        if not equal:
            a, b = _join_same_letters(a, b)
        joined[0].extend(a)
        joined[1].extend(b)
    return joined


def align(reference: Sequence[str], other: Sequence[str]) -> list[jiwer.AlignmentChunk]:
    """Align two lists of tokens. No token may contain a space."""
    return jiwer.process_words(" ".join(reference), " ".join(other)).alignments[0]


def _join_same_letters(a: Sequence[Token], b: Sequence[Token]) -> tuple[list[Token], list[Token]]:
    a_texts, b_texts = [token.text for token in a], [token.text for token in b]
    a_joined: list[Token] = []
    b_joined: list[Token] = []
    i = used = 0
    while i < len(a):
        for k in range(used, len(b)):
            sizes = _same_letters(a_texts, i, b_texts, k)
            if sizes:
                b_joined += [*b[used:k], _join(b[k : k + sizes[1]])]
                used = k + sizes[1]
                a_joined.append(_join(a[i : i + sizes[0]]))
                i += sizes[0]
                break
        else:
            a_joined.append(a[i])
            i += 1
    return a_joined, [*b_joined, *b[used:]]


def _same_letters(a: Sequence[str], i: int, b: Sequence[str], k: int) -> tuple[int, int] | None:
    """Return how many tokens from a[i] and b[k] on form the same letters, if the spaces differ."""
    left, right = a[i], b[k]
    i_end, k_end = i + 1, k + 1
    while left != right:
        if right.startswith(left) and i_end < len(a):
            left += a[i_end]
            i_end += 1
        elif left.startswith(right) and k_end < len(b):
            right += b[k_end]
            k_end += 1
        else:
            return None
    # Different spaces can change the meaning of numbers: "10 5" is not "105".
    return (i_end - i, k_end - k) if i_end - i != k_end - k and left.isalpha() else None


def _join(tokens: Sequence[Token]) -> Token:
    return Token("".join(token.text for token in tokens), tokens[0].first_word, tokens[-1].last_word)


def _clean(text: str) -> list[str]:
    tokens = (token.translate(_SIGNS) for token in _normalise(text).split())
    return [token for token in tokens if any(character.isalnum() for character in token)]


def _blank_brackets(text: str) -> str:
    """Remove bracketed passages but keep the spaces, so that the number of words stays the same."""
    return BRACKETS.sub(lambda match: " " * match.group().count(" "), text)


def _sections(a: Sequence[str], b: Sequence[str]) -> list[tuple[bool, int, int, int, int]]:
    """Align two token lists and merge neighbouring differences into one section."""
    sections: list[tuple[bool, int, int, int, int]] = []
    for chunk in align(a, b):
        equal = chunk.type == "equal"
        a1, b1 = chunk.ref_start_idx, chunk.hyp_start_idx
        if sections and not equal and not sections[-1][0]:
            _, a1, _, b1, _ = sections.pop()
        sections.append((equal, a1, chunk.ref_end_idx, b1, chunk.hyp_end_idx))
    return sections
