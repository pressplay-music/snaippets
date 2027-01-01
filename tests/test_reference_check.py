import json

import pytest

from snaippets import cli
from snaippets.compare import compare, error_rates, shared_errors, without
from snaippets.inputs import InputError
from snaippets.pipeline import run
from snaippets.recogniser import Transcript, Word


def heard(text):
    return Transcript(text, tuple(Word(w, 1 + n / 2, 1.5 + n / 2, None) for n, w in enumerate(text.split())))


def shared(reference, first, second):
    a = compare(reference, heard(first))
    positions = shared_errors(a, compare(reference, heard(second)))
    return [(a.errors[n].type, a.errors[n].expected, a.errors[n].heard) for n in sorted(positions)]


def test_same_error_in_both_models_is_shared():
    assert shared("about one cores today", "about one crores today", "about one crores today") == [
        ("replaced", "cores", "crores")
    ]


def test_different_or_absent_errors_are_not_shared():
    assert shared("Raju Vegesna spoke", "Raju Wexana spoke", "Raju Vegesana spoke") == []
    assert shared("Raju Vegesna spoke", "Raju Wexana spoke", "Raju Vegesna spoke") == []


def test_missing_and_invented_words():
    assert shared("it was very good", "it was good", "it was good") == [("missing", "very", None)]
    assert shared("it was good", "it was so good", "it was so good") == [("invented", None, "so")]
    assert shared("it was good", "it was so good", "it was good so") == []


def test_same_word_at_another_place_is_not_shared():
    assert shared("red car red bus", "bed car red bus", "red car bed bus") == []


def test_repeated_invented_word_is_shared_only_as_often_as_both_heard_it():
    assert shared("it was good", "it was so so good", "it was so good") == [("invented", None, "so")]


def test_positions_match_although_only_one_model_joined_words():
    reference = "our cashflow is at ten cores today"
    assert shared(
        reference, "our cash flow is at ten crores today", "our cashflow is at ten crores today"
    ) == [("replaced", "cores", "crores")]


def test_without_removes_errors_and_keeps_the_number_of_words():
    comparison = compare("We sold ten red cars", heard("We told ten bed cars"))
    remaining = without(comparison, {0})
    assert [error.expected for error in remaining.errors] == ["red"]
    assert error_rates([remaining])["wer"] == pytest.approx(1 / 5)


class FakeRecogniser:
    def __init__(self, text, model):
        self.identity = {"backend": "fake", "model": model}
        self.text = text

    def transcribe(self, samples, sample_rate):
        return heard(self.text)


@pytest.fixture
def folders(tmp_path, write_audio):
    write_audio(tmp_path / "audio" / "call.wav", seconds=20)
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / "call.txt").write_text(
        "We raise ten cores now. Raju Vegesna got seven cores. Good night."
    )
    return tmp_path / "audio", tmp_path / "text", tmp_path / "out"


FIRST = FakeRecogniser("We raise ten crores now. Raju Wexana got seven crores. Good night.", "small")
SECOND = FakeRecogniser("We raise ten crores now. Raju Vegesna got seven crores. Good night.", "large")


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_run_with_a_second_model(folders):
    summary = run(*folders, FIRST, checker=SECOND)

    (row,) = lines(folders[2] / "metadata.jsonl")
    assert row["text"] == "Raju Vegesna got seven cores."
    assert [error["expected"] for error in row["errors"]] == ["vegesna"]

    first, second = lines(folders[2] / "excluded.jsonl")
    assert first == {
        "recording": "call",
        "text": "We raise ten cores now.",
        "type": "replaced",
        "expected": "cores",
        "heard_original": "crores",
        "start": 2.5,
        "end": 3.0,
        "estimated": False,
    }
    assert second["text"] == "Raju Vegesna got seven cores."

    assert summary["errors"]["replaced"] == 3
    assert summary["error_rates"]["total"]["wer"] == pytest.approx(3 / 12)
    check = summary["reference_check"]
    assert check["recogniser"]["model"] == "large"
    assert check["excluded"] == 2
    assert check["errors"]["replaced"] == 1
    assert check["error_rates"]["total"]["wer"] == pytest.approx(1 / 12)
    assert check["error_rates"]["recordings"]["call"]["wer"] == pytest.approx(1 / 12)

    page = (folders[2] / "index.html").read_text()
    assert "We raise ten cores now." in page and "crores" in page
    assert "excluded.jsonl" in json.loads((folders[2] / "summary.json").read_text())["files"]


def test_run_without_a_second_model_has_no_excluded_errors(folders):
    summary = run(*folders, FIRST)
    assert "reference_check" not in summary
    assert not (folders[2] / "excluded.jsonl").exists()


def test_the_same_model_cannot_check_itself(folders):
    with pytest.raises(InputError, match="same model"):
        run(*folders, FIRST, checker=FakeRecogniser("", "small"))


def test_command_options(folders, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "FasterWhisper", {"small.en": FIRST, "large-v3-turbo": SECOND, "other": SECOND}.get
    )
    command = ["--audio", str(folders[0]), "--transcripts", str(folders[1]), "--no-cache", "--out"]
    assert cli.main([*command, str(tmp_path / "one"), "--check-reference"]) == 0
    assert "2 error(s) excluded" in capsys.readouterr().out
    assert cli.main([*command, str(tmp_path / "two"), "--check-reference", "--check-model", "other"]) == 0
    assert cli.main([*command, str(tmp_path / "three")]) == 0
    assert "excluded" not in capsys.readouterr().out.splitlines()[-2]
