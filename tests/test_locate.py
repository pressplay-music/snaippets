from pathlib import Path

import pytest

from snaippets.compare import compare, without
from snaippets.inputs import Recording
from snaippets.recogniser import Transcript, Word
from snaippets.snippets import plan_snippets


def plan(reference, heard, duration=100.0, exclude=(), **options):
    """heard is a list of (text, start, end)."""
    words = tuple(Word(text, start, end, None) for text, start, end in heard)
    transcript = Transcript(" ".join(word.text for word in words), words)
    comparison = without(compare(reference, transcript), exclude)
    recording = Recording("call", reference, Path("call.wav"))
    return plan_snippets(recording, comparison, transcript, duration, **options)


def spoken(text, start, step=0.5):
    """Words of step seconds each, without pauses."""
    return [(word, start + n * step, start + (n + 1) * step) for n, word in enumerate(text.split())]


def only(result):
    snippets, skipped = result
    assert len(snippets) == 1 and not skipped
    return snippets[0]


def spans(snippet):
    return [
        (e.error.type, pytest.approx(e.span.start), pytest.approx(e.span.end), e.span.estimated)
        for e in snippet.errors
    ]


def test_sentence_with_an_error_becomes_a_snippet_and_others_do_not():
    heard = spoken("All is well.", 1) + spoken("It took fifty minutes.", 10) + spoken("Good night.", 20)
    snippet = only(plan("All is well. It took fifteen minutes. Good night.", heard))
    assert (snippet.id, snippet.recording_id) == ("0001", "call")
    assert (snippet.text, snippet.heard) == ("It took fifteen minutes.", "It took fifty minutes.")
    assert (snippet.start, snippet.end) == (9.5, 12.5)
    assert spans(snippet) == [("replaced", 11.0, 11.5, False)]
    assert (snippet.errors[0].text_words, snippet.errors[0].heard_words) == ((2, 2), (2, 2))


def test_numbering_continues():
    snippets, _ = plan("It was very good.", spoken("It was good.", 1), first_number=12)
    assert snippets[0].id == "0012"


def test_no_errors_no_snippets():
    assert plan("All is well.", spoken("All is well.", 1)) == ([], [])


def test_several_errors_give_one_snippet():
    snippet = only(plan("We sold ten red cars today.", spoken("We told ten bed cars today.", 1)))
    assert [e.error.expected for e in snippet.errors] == ["sold", "red"]


def test_missing_word_between_recognised_words():
    heard = [("It", 1, 1.5), ("was", 1.5, 2), ("good.", 3, 3.5)]
    snippet = only(plan("It was very good.", heard))
    assert spans(snippet) == [("missing", 2, 3, True)]
    assert (snippet.errors[0].text_words, snippet.errors[0].heard_words) == ((2, 2), None)


def test_missing_words_at_the_file_boundaries():
    first, last = (
        only(plan("It was good.", [("was", 1, 2), ("good.", 2, 3)])),
        only(plan("It was good.", [("It", 1, 2), ("was", 2, 3)], duration=4.0)),
    )
    assert spans(first) == [("missing", 0, 1, True)]
    assert first.start == 0
    assert spans(last) == [("missing", 3, 4, True)]
    assert last.end == 4


def test_missing_words_on_both_sides_of_a_sentence_break_share_the_gap():
    heard = [("We", 1, 2), ("sell", 2, 3), ("is", 5, 6), ("good.", 6, 7)]
    (a, b), _ = plan("We sell cars. That is good.", heard)
    assert spans(a) == [("missing", 3, 4, True)]
    assert spans(b) == [("missing", 4, 5, True)]
    assert a.end == b.start == 4


@pytest.mark.parametrize(("pause", "cut"), [(0.4, 0.2), (3.0, 0.5), (0.0, 0.0)])
def test_cut_lies_in_the_middle_of_the_pause_or_at_the_padding(pause, cut):
    heard = spoken("It was god.", 1) + spoken("He loft.", 2.5 + pause)
    (a, b), _ = plan("It was good. He left.", heard)
    assert a.end == pytest.approx(2.5 + cut)
    assert b.start == pytest.approx(2.5 + pause - cut)


def test_invented_word_far_from_its_sentence_is_inside_the_snippet():
    heard = spoken("All is well.", 1) + [("Thanks", 4.5, 5.0)] + spoken("Good night.", 20)
    snippet = only(plan("All is well. Good night.", heard))
    assert snippet.text == "All is well."
    assert snippet.heard == "All is well. Thanks"
    assert snippet.end == 5.5
    assert spans(snippet) == [("invented", 4.5, 5.0, False)]
    assert (snippet.errors[0].text_words, snippet.errors[0].heard_words) == (None, (3, 3))


def test_invented_word_belongs_to_the_closer_sentence():
    heard = spoken("All is well.", 1) + [("So", 19.0, 19.5)] + spoken("Good night.", 20)
    assert only(plan("All is well. Good night.", heard)).text == "Good night."


def test_bad_word_times_never_give_a_negative_range():
    heard = [
        ("We", 1, 9),
        ("told", 2, 2),
        ("bed", 1.5, 1.2),
        ("cars.", 3, 200),
        ("He", 4, 5),
        ("loft.", 5, 300),
    ]
    snippets, _ = plan("We sold red cars. He left.", heard, duration=10.0)
    assert len(snippets) == 2
    for snippet in snippets:
        assert 0 <= snippet.start < snippet.end <= 10
        for error in snippet.errors:
            assert snippet.start <= error.span.start <= error.span.end <= snippet.end


def test_unrecognised_sentence_without_room_is_skipped():
    heard = [("Hello.", 1, 2), ("Goodbye.", 2.3, 3)]
    snippets, skipped = plan("Hello. This was never said here. Goodbye.", heard)
    assert snippets == []
    assert [(s.recording_id, s.text, s.reason) for s in skipped] == [
        ("call", "This was never said here.", "no_position")
    ]


def test_unrecognised_sentence_with_enough_room_is_extracted():
    heard = [("Hello.", 1, 2), ("Goodbye.", 5, 6)]
    snippet = only(plan("Hello. This was not heard. Goodbye.", heard))
    assert (snippet.text, snippet.heard, snippet.start, snippet.end) == ("This was not heard.", "", 2, 5)


def test_nothing_recognised_at_all():
    snippets, _ = plan("Hello there. Goodbye.", [], duration=6.0)
    assert [(s.text, s.start, s.end) for s in snippets] == [("Hello there.", 0, 4), ("Goodbye.", 4, 6)]


def test_long_text_without_punctuation_is_divided_at_the_longest_pauses():
    texts = ["a1 b1 c1 d1", "a2 b2 c2 d2", "a3 b3 c3 d3"]
    heard = [
        word for text, start in zip(texts, (0, 24, 48), strict=True) for word in spoken(text, start, step=5.0)
    ]
    wrong = [("x" if word == "b3" else word, start, end) for word, start, end in heard]
    snippet = only(plan(" ".join(texts), wrong, duration=70.0))
    assert snippet.text == "a3 b3 c3 d3"
    everywhere = [("x" if word[0] == "b" else word, start, end) for word, start, end in heard]
    snippets, _ = plan(" ".join(texts), everywhere, duration=70.0)
    assert [s.text for s in snippets] == texts
    assert all(s.end - s.start <= 30 for s in snippets)


def test_long_sentence_without_pauses_is_divided_in_the_middle():
    words = " ".join(f"word{chr(97 + n)}" for n in range(20))
    heard = [("x", start, end) for _, start, end in spoken(words, 0, step=2.0)]
    snippets, _ = plan(words, heard, duration=40.0)
    assert [len(s.text.split()) for s in snippets] == [10, 10]


def test_bracketed_passage_stays_in_the_text():
    heard = spoken("He said", 1) + spoken("twice a day.", 4)
    snippet = only(plan("He said <inaudible> twice per day.", heard))
    assert snippet.text == "He said <inaudible> twice per day."
    assert snippet.errors[0].text_words == (4, 4)


def test_excluded_errors_produce_no_snippet():
    heard = spoken("We told ten bed cars.", 1)
    assert plan("We sold ten red cars.", heard, exclude={0, 1}) == ([], [])
    assert [e.error.expected for e in only(plan("We sold ten red cars.", heard, exclude={0})).errors] == [
        "red"
    ]


def test_wrong_number_at_the_end_of_a_sentence_stays_in_its_sentence():
    reference = "We started in 2020. One thing changed."
    snippet = only(plan(reference, spoken("We started in 2030. One thing changed.", 1)))
    assert (snippet.text, snippet.heard) == ("We started in 2020.", "We started in 2030.")
    assert (snippet.errors[0].text_words, snippet.errors[0].heard_words) == ((3, 3), (3, 3))


def test_snippet_without_any_audio_is_skipped():
    heard = [("All.", 1, 1.5), ("Yeah.", 1.5, 1.5), ("Good.", 1.5, 2)]
    snippets, skipped = plan("All. Yes. Good.", heard)
    assert snippets == []
    assert [(s.text, s.reason) for s in skipped] == [("Yes.", "no_position")]
