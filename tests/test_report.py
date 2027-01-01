import json

import pytest

from snaippets.compare import Error
from snaippets.report import write_report
from snaippets.snippets import LocatedError, Snippet, Span, cut

REPLACED = LocatedError(Error("replaced", "15", "50", 2, 2), Span(11.0, 11.5), (2, 2), (2, 2))
MISSING = LocatedError(Error("missing", "there", None, 4, None), Span(12.0, 12.4, True), (4, 4), None)
INVENTED = LocatedError(Error("invented", None, "the", 7, 6), Span(1.0, 1.25), None, (1, 1))

FIRST = Snippet(
    "0001",
    "a/call",
    "It took fifteen minutes there.",
    "It took fifty minutes",
    9.5,
    12.5,
    (REPLACED, MISSING),
)
SECOND = Snippet("0002", "a/call", "<script>alert(1)</script> & more", "<b>x</b> the", 0.25, 1.5, (INVENTED,))

SUMMARY = {
    "recogniser": {"backend": "fake", "model": "tiny"},
    "recordings": 1,
    "sentences": 5,
    "error_rates": {
        "total": {"wer": 0.3, "replaced": 0.1, "missing": 0.1, "invented": 0.1},
        "recordings": {"a/call": {"wer": 0.3, "replaced": 0.1, "missing": 0.1, "invented": 0.1}},
    },
    "errors": {"replaced": 1, "missing": 1, "invented": 1},
    "uncounted": 2,
    "snippets": 2,
    "skipped": [{"recording": "a/call", "text": "Never <i>said</i>.", "reason": "no_position"}],
}


@pytest.fixture
def report(tmp_path, write_audio):
    folder = tmp_path / "report"
    cut(write_audio(tmp_path / "call.wav", seconds=13), [FIRST, SECOND], folder / "snippets")
    write_report(folder, [FIRST, SECOND], SUMMARY, {"a/call": 16000})
    return folder


def test_metadata(report):
    first, second = [json.loads(line) for line in (report / "metadata.jsonl").read_text().splitlines()]
    assert first == {
        "original_file_name": "snippets/0001_original.wav",
        "snippet_id": "0001",
        "recording": "a/call",
        "text": "It took fifteen minutes there.",
        "heard_original": "It took fifty minutes",
        "error_types": ["replaced", "missing"],
        "errors": [
            {
                "type": "replaced",
                "expected": "15",
                "heard_original": "50",
                "start": 11.0,
                "end": 11.5,
                "estimated": False,
            },
            {
                "type": "missing",
                "expected": "there",
                "heard_original": None,
                "start": 12.0,
                "end": 12.4,
                "estimated": True,
            },
        ],
        "snippet_start": 9.5,
        "snippet_end": 12.5,
        "sample_rate": 16000,
    }
    assert second["error_types"] == ["invented"]


def test_loads_as_an_audio_dataset(report, tmp_path, monkeypatch):
    from datasets import Audio, load_dataset

    # datasets requires PyTorch to store an audio column, even if only the path is stored. This replaces that
    # single step, so that the test does not need PyTorch.
    monkeypatch.setattr(Audio, "encode_example", lambda self, path: {"bytes": None, "path": path})
    data = load_dataset("audiofolder", data_dir=str(report), split="train", cache_dir=str(tmp_path / "cache"))
    data = data.cast_column("original", Audio(decode=False))
    assert len(data) == 2
    assert data[0]["original"]["path"].endswith("0001_original.wav")
    assert data.filter(lambda row: "invented" in row["error_types"])["snippet_id"][:] == ["0002"]


def test_summary_lists_every_file(report):
    summary = json.loads((report / "summary.json").read_text())
    assert summary["uncounted"] == 2
    present = {path.relative_to(report).as_posix() for path in report.rglob("*") if path.is_file()}
    assert set(summary["files"]) == present
    assert len(present) == 5


def test_page_escapes_text_and_marks_errors(report):
    page = (report / "index.html").read_text()
    assert "<script>alert" not in page and "<b>x</b>" not in page and "<i>said" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; more" in page
    assert '<mark class="replaced">fifteen</mark>' in page
    assert '<mark class="replaced">fifty</mark>' in page
    assert '<mark class="missing">there.</mark>' in page
    assert '<mark class="invented">the</mark>' in page
    assert '<audio controls preload="none" src="snippets/0001_original.wav"' in page


def test_page_needs_no_network(report):
    page = (report / "index.html").read_text()
    assert "http:" not in page and "https:" not in page and "//cdn" not in page


def test_report_without_snippets(tmp_path):
    write_report(tmp_path / "report", [], {**SUMMARY, "snippets": 0, "skipped": []}, {})
    assert (tmp_path / "report" / "metadata.jsonl").read_text() == ""
    assert "No errors were found" in (tmp_path / "report" / "index.html").read_text()
