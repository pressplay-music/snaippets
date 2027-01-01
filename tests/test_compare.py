import pytest

from snaippets.compare import Comparison, compare, error_rates
from snaippets.recogniser import Transcript, Word


def heard(text: str) -> Transcript:
    return Transcript(text, tuple(Word(w, float(n), n + 0.5, None) for n, w in enumerate(text.split())))


def errors(comparison: Comparison) -> list[tuple[str, str | None, str | None]]:
    return [(error.type, error.expected, error.heard) for error in comparison.errors]


def test_equal_text_written_differently_has_no_errors():
    result = compare("We'll pay twenty-one dollars, OK?", heard("we will pay $21 ok"))
    assert result.errors == ()
    assert error_rates([result]) == {"wer": 0, "replaced": 0, "missing": 0, "invented": 0}


def test_replaced():
    result = compare("It took fifteen minutes.", heard("It took fifty minutes."))
    assert errors(result) == [("replaced", "15", "50")]
    assert (result.errors[0].ref_index, result.errors[0].hyp_index) == (2, 2)
    assert result.matches == (0, 1, 2, 3)


def test_missing():
    result = compare("It was very good.", heard("It was good."))
    assert errors(result) == [("missing", "very", None)]
    assert (result.errors[0].ref_index, result.errors[0].hyp_index) == (2, None)
    assert result.matches == (0, 1, None, 2)


def test_invented():
    result = compare("It was good.", heard("It was really good."))
    assert errors(result) == [("invented", None, "really")]
    assert (result.errors[0].ref_index, result.errors[0].hyp_index) == (2, 2)


def test_invented_at_the_end_points_behind_the_last_word():
    result = compare("It was good.", heard("It was good. Thanks."))
    assert result.errors[0].ref_index == 3


def test_nothing_recognised():
    result = compare("It was good.", heard(""))
    assert [e.type for e in result.errors] == ["missing"] * 3
    assert error_rates([result])["wer"] == 1.0


@pytest.mark.parametrize(
    ("reference", "recognised", "missing"),
    [
        ("I, I will go.", "I will go", "i"),
        ("In tw- 2020 we", "In 2020 we", "tw"),
        ("The pol-, policy", "The policy", "pol"),
    ],
)
def test_stutters_are_not_counted(reference, recognised, missing):
    result = compare(reference, heard(recognised))
    assert (result.errors, result.uncounted, result.counted_words) == ((), 1, len(reference.split()) - 1)
    strict = compare(reference, heard(recognised), ignore_stutters=False)
    assert errors(strict) == [("missing", missing, None)]
    assert strict.uncounted == 0


def test_repeated_word_that_was_never_heard_is_one_error():
    result = compare("I, I, I will go.", heard("will go"))
    assert errors(result) == [("missing", "i", None)]
    assert result.uncounted == 2


def test_repetition_invented_by_the_recogniser_counts():
    assert errors(compare("I will go.", heard("I I will go"))) == [("invented", None, "i")]


def test_speech_at_a_bracket_is_not_counted():
    result = compare("It was <inaudible> good.", heard("It was not that good"))
    assert (result.errors, result.uncounted, result.counted_words) == ((), 2, 3)


def test_rates_are_totals_over_all_recordings():
    first = compare("red green blue black", heard("red green blue black"))
    second = compare("It was very good today also", heard("It was good today so yes"))
    rates = error_rates([first, second])
    assert rates["missing"] == pytest.approx(1 / 10)
    assert rates["replaced"] == pytest.approx(1 / 10)
    assert rates["invented"] == pytest.approx(1 / 10)
    assert rates["wer"] == pytest.approx(3 / 10)


@pytest.mark.parametrize(
    ("reference", "recognised"),
    [
        ("Our cashflow is good.", "our cash flow is good"),
        ("A water mark here.", "a watermark here"),
        ("The macroclimate and the cap backs", "the macro climate and the capbacks"),
    ],
)
def test_same_letters_with_other_spaces_are_no_error(reference, recognised):
    result = compare(reference, heard(recognised))
    assert result.errors == ()
    assert result.counted_words == len(reference.split())


def test_joined_words_keep_the_time_of_all_their_parts():
    result = compare("Our cashflow is good.", heard("our cash flow is good"))
    match = result.hyp[result.matches[1]]
    assert (match.text, match.first_word, match.last_word) == ("cashflow", 1, 2)


def test_errors_next_to_differently_spaced_words_are_kept():
    result = compare("We saw a water mark there.", heard("we saw the watermark here"))
    assert errors(result) == [("replaced", "a", "the"), ("replaced", "there", "here")]


def test_numbers_with_other_spaces_stay_an_error():
    assert compare("It was 10 5 then.", heard("it was 105 then")).errors != ()


@pytest.mark.parametrize(
    ("reference", "recognised"),
    [
        ("It's, it's good.", "It's good"),
        ("We're, we're, we're here.", "We're here"),
        ("I don't, don't know.", "I don't know"),
        ("I, I'm going.", "I'm going"),
    ],
)
def test_repeated_contractions_are_stutters(reference, recognised):
    assert compare(reference, heard(recognised)).errors == ()


def test_repeated_contraction_that_was_never_heard_is_counted_once():
    assert errors(compare("It's, it's good.", heard("good"))) == [
        ("missing", "it", None),
        ("missing", "is", None),
    ]


def test_wrong_number_before_a_number_word_in_the_next_sentence():
    result = compare(
        "We started in 2020. One thing changed.", heard("We started in 2030. One thing changed.")
    )
    assert errors(result) == [("replaced", "2020", "2030")]
