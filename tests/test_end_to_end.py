import json

import numpy as np
import pytest

from snaippets import cli, pipeline
from snaippets.inputs import InputError
from snaippets.pipeline import run
from snaippets.recogniser import Transcript, Word

REFERENCE = "All is well. It took fifteen minutes. Good night."


class FakeRecogniser:
    """Return prepared text, chosen by the length of the audio in whole seconds. One word per half second."""

    identity = {"backend": "fake", "model": "fake"}

    def __init__(self, heard):
        self.heard = heard
        self.calls = 0

    def transcribe(self, samples, sample_rate):
        self.calls += 1
        text = self.heard[round(len(samples) / sample_rate)]
        if isinstance(text, Exception):
            raise text
        words = tuple(Word(w, 1 + n / 2, 1.5 + n / 2, None) for n, w in enumerate(text.split()))
        return Transcript(text, words)


@pytest.fixture
def folders(tmp_path, write_audio):
    """Two recordings: b is 10 s long, a/one 20 s."""
    write_audio(tmp_path / "audio" / "b.wav", seconds=10)
    write_audio(tmp_path / "audio" / "a" / "one.wav", seconds=20)
    (tmp_path / "text" / "a").mkdir(parents=True)
    (tmp_path / "text" / "b.txt").write_text(REFERENCE)
    (tmp_path / "text" / "a" / "one.txt").write_text(REFERENCE)
    return tmp_path / "audio", tmp_path / "text", tmp_path / "out"


def metadata(out):
    return [json.loads(line) for line in (out / "metadata.jsonl").read_text().splitlines()]


def names(folder):
    return sorted(path.name for path in folder.iterdir())


def test_full_run(folders, tmp_path):
    heard = {
        10: "All was well. It took fifty minutes. Good night.",
        20: "All is well. It took fifty minutes. Good.",
    }
    summary = run(*folders, FakeRecogniser(heard))

    rows = metadata(folders[2])
    assert [(r["snippet_id"], r["recording"], r["text"]) for r in rows] == [
        ("0001", "a/one", "It took fifteen minutes."),
        ("0002", "a/one", "Good night."),
        ("0003", "b", "All is well."),
        ("0004", "b", "It took fifteen minutes."),
    ]
    assert names(folders[2] / "snippets") == [f"000{n}_original.wav" for n in (1, 2, 3, 4)]
    assert names(tmp_path) == ["audio", "out", "text"]

    saved = json.loads((folders[2] / "summary.json").read_text())
    assert saved["errors"] == {"replaced": 3, "missing": 1, "invented": 0}
    assert saved["error_rates"]["total"]["wer"] == pytest.approx(4 / 18)
    assert saved["error_rates"]["recordings"]["b"]["wer"] == pytest.approx(2 / 9)
    assert (saved["recordings"], saved["sentences"], saved["snippets"], saved["warnings"]) == (2, 6, 4, [])
    assert saved["settings"] == {"padding": 0.5, "max_length": 30.0, "ignore_stutters": True}
    assert {"version", "started", "seconds", "cache_hits", "ignored_transcripts", "skipped"} <= saved.keys()
    assert {k: v for k, v in saved.items() if k != "files"} == summary


def test_run_without_errors_writes_a_report(folders):
    summary = run(*folders, FakeRecogniser({10: REFERENCE, 20: REFERENCE}))
    assert summary["snippets"] == 0
    assert metadata(folders[2]) == []
    assert (folders[2] / "index.html").exists()


@pytest.mark.parametrize("identity", [{}, {"version": 3}, {"model": "chain 3"}])
def test_identity_of_a_custom_recogniser_needs_no_certain_keys(folders, identity):
    recogniser, checker = (FakeRecogniser({10: REFERENCE, 20: REFERENCE}) for _ in range(2))
    recogniser.identity, checker.identity = identity, {**identity, "second": True}
    run(*folders, recogniser, checker=checker)
    page = (folders[2] / "index.html").read_text()
    assert all(str(value) in page for value in identity.values())


def test_changed_settings_need_no_recogniser_call(folders, tmp_path):
    heard = {10: "All is well. It took fifty minutes. Good night.", 20: REFERENCE}
    first, second = FakeRecogniser(heard), FakeRecogniser(heard)
    run(*folders, first, cache_dir=tmp_path / "cache")
    summary = run(*folders[:2], tmp_path / "out2", second, padding=0.1, cache_dir=tmp_path / "cache")
    assert (first.calls, second.calls, summary["cache_hits"]) == (2, 0, 2)


def test_nothing_recognised(folders):
    summary = run(*folders, FakeRecogniser({10: "", 20: REFERENCE}))
    assert summary["errors"]["missing"] == 9
    assert len(metadata(folders[2])) == 3


def test_wrong_transcript_gives_a_warning(folders):
    (folders[1] / "b.txt").write_text("Something else entirely was written down here, about other things.")
    summary = run(*folders, FakeRecogniser({10: REFERENCE, 20: REFERENCE}))
    (warning,) = summary["warnings"]
    assert "b" in warning and "transcript" in warning


def test_mostly_single_sentences_give_a_warning(folders):
    for path in folders[1].rglob("*.txt"):
        path.write_text("All is well.")
    summary = run(*folders, FakeRecogniser({10: "All is well.", 20: "All is well."}))
    (warning,) = summary["warnings"]
    assert "one sentence" in warning


def test_existing_files_are_never_touched(folders):
    folders[2].mkdir()
    (folders[2] / "mine.txt").write_text("keep")
    recogniser = FakeRecogniser({})
    with pytest.raises(InputError, match="not empty"):
        run(*folders, recogniser)
    assert names(folders[2]) == ["mine.txt"]
    assert recogniser.calls == 0


def test_empty_output_folder_is_accepted_and_missing_parents_are_created(folders, tmp_path):
    folders[2].mkdir()
    run(*folders, FakeRecogniser({10: REFERENCE, 20: REFERENCE}))
    run(*folders[:2], tmp_path / "x" / "y", FakeRecogniser({10: REFERENCE, 20: REFERENCE}))
    assert (folders[2] / "index.html").exists() and (tmp_path / "x" / "y" / "index.html").exists()


@pytest.mark.parametrize("place", ["audio", "text"])
def test_output_inside_an_input_folder_is_rejected(folders, tmp_path, place):
    with pytest.raises(InputError, match="inside"):
        run(*folders[:2], tmp_path / place / "report", FakeRecogniser({}))


@pytest.mark.parametrize(
    "options", [{"padding": -1}, {"padding": float("nan")}, {"max_length": 1}, {"max_length": 0}]
)
def test_invalid_settings(folders, options):
    with pytest.raises(InputError):
        run(*folders, FakeRecogniser({}), **options)


def test_failure_while_writing_leaves_nothing_behind(folders, tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "write_report", fail)
    with pytest.raises(OSError, match="disk full"):
        run(*folders, FakeRecogniser({10: "All was well.", 20: REFERENCE}))
    assert names(tmp_path) == ["audio", "text"]


@pytest.fixture
def command(folders, tmp_path, monkeypatch):
    """Run the command line with a fake recogniser and a temporary home folder."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    heard = {10: "All was well. It took fifteen minutes. Good night.", 20: REFERENCE}
    created = []

    def create(model):
        created.append((model, FakeRecogniser(heard)))
        return created[-1][1]

    monkeypatch.setattr(cli, "FasterWhisper", create)
    audio, text, out = map(str, folders)

    def call(*options):
        return cli.main(["--audio", audio, "--transcripts", text, "--out", out, *options])

    call.created, call.heard = created, heard
    return call


def test_command(command, folders, tmp_path, capsys):
    assert command("--model", "base.en") == 0
    assert command.created[0][0] == "base.en"
    output = capsys.readouterr()
    assert "1 snippet" in output.out and str(folders[2] / "index.html") in output.out
    assert "a/one" in output.err and "a/one" not in output.out
    assert len(list((tmp_path / "home" / ".cache" / "snaippets").iterdir())) == 2


def test_command_without_cache(command, tmp_path):
    assert command("--no-cache") == 0
    assert not (tmp_path / "home").exists()


def test_command_reports_every_input_problem(command, folders, capsys):
    (folders[1] / "b.txt").unlink()
    (folders[1] / "a" / "one.txt").write_text("")
    assert command() == 2
    error = capsys.readouterr().err
    assert "no transcript" in error and "no words" in error


def test_command_reports_other_errors_without_a_traceback(command, capsys):
    command.heard[20] = OSError("no connection")
    assert command() == 1
    assert "no connection" in capsys.readouterr().err


@pytest.mark.parametrize("options", [["--unknown"], ["--padding", "x"]])
def test_wrong_options_exit_with_2(command, options):
    with pytest.raises(SystemExit) as caught:
        command(*options)
    assert caught.value.code == 2


def test_samples_reach_the_recogniser_as_mono(folders, write_audio):
    write_audio(folders[0] / "b.wav", seconds=10, channels=2)

    class Checking(FakeRecogniser):
        def transcribe(self, samples, sample_rate):
            assert samples.ndim == 1 and samples.dtype == np.float32
            return super().transcribe(samples, sample_rate)

    run(*folders, Checking({10: REFERENCE, 20: REFERENCE}))
