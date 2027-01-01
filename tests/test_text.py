import pytest

from snaippets.text import Token, bracket_gaps, split_sentences, tokenize


def texts(reference: str) -> list[str]:
    return [sentence.text for sentence in split_sentences(reference)]


def linked(text: str) -> list[tuple[str, int, int]]:
    return [(token.text, token.first_word, token.last_word) for token in tokenize(text.split())]


def test_abbreviations_and_decimals_do_not_end_a_sentence():
    assert texts("Dr. Smith paid 4.5 percent. Then he left.") == [
        "Dr. Smith paid 4.5 percent.",
        "Then he left.",
    ]


def test_blank_line_always_ends_a_sentence():
    assert texts("and then we\n\nSorry, go ahead.") == ["and then we", "Sorry, go ahead."]


def test_single_line_breaks_do_not_change_the_words():
    assert texts("This is one\nsentence here. And\ntwo.") == ["This is one sentence here.", "And two."]


def test_sentences_cover_every_word_once():
    reference = 'Well... "Is it?" he asked. Yes!  No.\n\n<inaudible>.\n\nU.S. sales rose 3.2%, i.e. a lot. OK'
    sentences = split_sentences(reference)
    assert [sentence.index for sentence in sentences] == list(range(len(sentences)))
    covered = [n for s in sentences for n in range(s.first_word, s.last_word + 1)]
    assert covered == list(range(len(reference.split())))


def test_text_without_punctuation_is_one_sentence():
    assert texts("so we went there and it was fine") == ["so we went there and it was fine"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("He said twenty-one.", [("he", 0, 0), ("said", 1, 1), ("21", 2, 2)]),
        ("about twenty one people", [("about", 0, 0), ("21", 1, 2), ("people", 3, 3)]),
        ("about two hundred thousand people", [("about", 0, 0), ("200000", 1, 3), ("people", 4, 4)]),
        ("I won't go", [("i", 0, 0), ("will", 1, 1), ("not", 1, 1), ("go", 2, 2)]),
        ("paid $5 or 5%", [("paid", 0, 0), ("5", 1, 1), ("or", 2, 2), ("5", 3, 3)]),
        ("five dollars now", [("5", 0, 1), ("now", 2, 2)]),
        ("well - um, yes", [("well", 0, 0), ("yes", 3, 3)]),
        ("so [no audio here] yes", [("so", 0, 0), ("yes", 4, 4)]),
        ("so (laughs out loud), yes", [("so", 0, 0), ("yes", 4, 4)]),
        ("... <inaudible>", []),
        ("", []),
    ],
)
def test_tokens_are_linked_to_their_source_words(text, expected):
    assert linked(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("it was <inaudible> good", {2}),
        ("<unk>, it was", {0}),
        ("it was [no audio]", {2}),
        ("it[noise] was", {1}),
        ("it was good", set()),
    ],
)
def test_bracket_gaps(text, expected):
    words = text.split()
    assert bracket_gaps(words, tokenize(words)) == expected


def test_token_is_a_value():
    assert Token("a", 0, 0) == Token("a", 0, 0)


def test_numbers_are_not_joined_across_sentences():
    words = ["We", "started", "in", "2020.", "One", "thing", "changed."]
    assert [t.text for t in tokenize(words)] == ["we", "started", "in", "2020", "one", "thing", "changed"]


def test_unclosed_bracket_does_not_hide_the_following_text():
    words = ["This", "[inaudible", "is", "heard.", "And", "this", "too.", "[laughs]", "Yes."]
    assert [t.text for t in tokenize(words)] == [
        "this",
        "inaudible",
        "is",
        "heard",
        "and",
        "this",
        "too",
        "yes",
    ]


def test_bracketed_passage_with_several_sentences():
    words = ["Well,", "[no", "audio.", "Please", "wait.]", "thanks."]
    assert [t.text for t in tokenize(words)] == ["well", "thanks"]
