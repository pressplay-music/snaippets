from pathlib import Path

import pytest

from snaippets.inputs import InputError, load_recordings


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    folder = tmp_path / "audio"
    folder.mkdir()
    return folder


@pytest.fixture
def transcripts(tmp_path: Path) -> Path:
    folder = tmp_path / "transcripts"
    folder.mkdir()
    return folder


def test_loads_recordings_sorted_with_nested_ids(audio, transcripts, write_audio):
    write_audio(audio / "b.wav")
    write_audio(audio / "a" / "call_01.wav", channels=2)
    (transcripts / "a").mkdir()
    (transcripts / "a" / "call_01.txt").write_text("Hello there.")
    (transcripts / "b.txt").write_text("Good morning.")

    recordings, ignored = load_recordings(audio, transcripts)

    assert [(r.id, r.reference) for r in recordings] == [
        ("a/call_01", "Hello there."),
        ("b", "Good morning."),
    ]
    assert recordings[0].audio == audio / "a" / "call_01.wav"
    assert ignored == 0


def test_dots_in_file_names_are_part_of_the_id(audio, transcripts, write_audio):
    write_audio(audio / "call.v2.wav")
    (transcripts / "call.v2.txt").write_text("Hello.")
    assert load_recordings(audio, transcripts)[0][0].id == "call.v2"


def test_extra_transcripts_are_counted(audio, transcripts, write_audio):
    write_audio(audio / "a.wav")
    (transcripts / "a.txt").write_text("Hello.")
    (transcripts / "unused.txt").write_text("Nobody said this.")
    recordings, ignored = load_recordings(audio, transcripts)
    assert [r.id for r in recordings] == ["a"]
    assert ignored == 1


def test_upper_case_extension_bom_and_windows_line_endings(audio, transcripts, write_audio):
    write_audio(audio / "a.WAV")
    (transcripts / "a.txt").write_bytes(b"\xef\xbb\xbfHello.\r\n\r\nGoodbye.\r\n")
    recordings, _ = load_recordings(audio, transcripts)
    assert recordings[0].reference == "Hello.\n\nGoodbye.\n"


def test_other_and_hidden_files_are_skipped(audio, transcripts, write_audio):
    write_audio(audio / "a.wav")
    (audio / "notes.md").write_text("not audio")
    (audio / ".DS_Store").write_bytes(b"x")
    (audio / "._a.wav").write_bytes(b"macOS metadata")
    (transcripts / "a.txt").write_text("Hello.")
    assert [r.id for r in load_recordings(audio, transcripts)[0]] == ["a"]


def test_all_problems_are_reported_together(audio, transcripts, write_audio):
    write_audio(audio / "no_transcript.wav")
    write_audio(audio / "empty.wav")
    (transcripts / "empty.txt").write_text("<inaudible> [noise] ...\n")
    (audio / "broken.wav").write_bytes(b"this is not audio")
    (transcripts / "broken.txt").write_text("Hello.")
    (audio / "phone.m4a").write_bytes(b"x")
    write_audio(audio / "twice.wav")
    write_audio(audio / "twice.flac")
    (transcripts / "twice.txt").write_text("Hello.")
    write_audio(audio / "latin.wav")
    (transcripts / "latin.txt").write_bytes("Café.".encode("latin-1"))
    write_audio(audio / "silent.wav", seconds=0)
    (transcripts / "silent.txt").write_text("Hello.")

    with pytest.raises(InputError) as caught:
        load_recordings(audio, transcripts)

    problems = caught.value.problems
    expected = {
        "no_transcript.wav": "no transcript",
        "empty.txt": "no words",
        "broken.wav": "cannot be read",
        "phone.m4a": "not supported",
        "twice": "more than one audio file",
        "latin.txt": "UTF-8",
        "silent.wav": "no audio",
    }
    assert len(problems) == len(expected)
    for name, reason in expected.items():
        assert any(name in p and reason in p for p in problems), (name, problems)
    assert all(p in str(caught.value) for p in problems)


def test_folder_without_audio(audio, transcripts):
    with pytest.raises(InputError, match="no audio files"):
        load_recordings(audio, transcripts)


def test_missing_folders(tmp_path):
    with pytest.raises(InputError) as caught:
        load_recordings(tmp_path / "x", tmp_path / "y")
    assert len(caught.value.problems) == 2


def test_transcript_with_nothing_but_fillers_has_no_words(audio, transcripts, write_audio):
    write_audio(audio / "a.wav")
    (transcripts / "a.txt").write_text("Um, uh. Mhm.")
    with pytest.raises(InputError, match="no words"):
        load_recordings(audio, transcripts)
