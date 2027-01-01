"""Write the metadata, the summary and the HTML page."""

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined

from snaippets.compare import ERROR_TYPES
from snaippets.snippets import Snippet, WordRange, file_name


def write_report(
    folder: Path,
    snippets: Sequence[Snippet],
    summary: Mapping[str, Any],
    sample_rates: Mapping[str, int],
    excluded: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Write metadata.jsonl, index.html, summary.json and, if the reference was checked, excluded.jsonl.

    sample_rates contains one rate per recording ID.
    """
    folder.mkdir(parents=True, exist_ok=True)
    _write_lines(folder / "metadata.jsonl", [_metadata(s, sample_rates[s.recording_id]) for s in snippets])
    if excluded is not None:
        _write_lines(folder / "excluded.jsonl", excluded)

    environment = Environment(loader=PackageLoader("snaippets"), autoescape=True, undefined=StrictUndefined)
    page = environment.get_template("index.html.j2").render(
        summary=summary,
        check=summary.get("reference_check"),
        entries=[_entry(snippet) for snippet in snippets],
        excluded=[{**row, "time": _clock(row["start"])} for row in excluded or ()],
        error_types=ERROR_TYPES,
    )
    (folder / "index.html").write_text(page, encoding="utf-8")

    files = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    content = {**summary, "files": sorted(files | {"summary.json"})}
    text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    (folder / "summary.json").write_text(text, encoding="utf-8")


def _write_lines(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _audio(snippet: Snippet) -> str:
    return f"snippets/{file_name(snippet)}"


def _error_types(snippet: Snippet) -> list[str]:
    found = {located.error.type for located in snippet.errors}
    return [type for type in ERROR_TYPES if type in found]


def _metadata(snippet: Snippet, sample_rate: int) -> dict[str, Any]:
    """Follow the Hugging Face audio folder format: "original_file_name" becomes the column "original"."""
    return {
        "original_file_name": _audio(snippet),
        "snippet_id": snippet.id,
        "recording": snippet.recording_id,
        "text": snippet.text,
        "heard_original": snippet.heard,
        "error_types": _error_types(snippet),
        "errors": [
            {
                "type": located.error.type,
                "expected": located.error.expected,
                "heard_original": located.error.heard,
                "start": round(located.span.start, 3),
                "end": round(located.span.end, 3),
                "estimated": located.span.estimated,
            }
            for located in snippet.errors
        ],
        "snippet_start": round(snippet.start, 3),
        "snippet_end": round(snippet.end, 3),
        "sample_rate": sample_rate,
    }


def _entry(snippet: Snippet) -> dict[str, Any]:
    return {
        "id": snippet.id,
        "recording": snippet.recording_id,
        "time": f"{_clock(snippet.start)} – {_clock(snippet.end)}",
        "audio": _audio(snippet),
        "types": _error_types(snippet),
        "text": _mark(snippet.text, ((e.error.type, e.text_words) for e in snippet.errors)),
        "heard": _mark(snippet.heard, ((e.error.type, e.heard_words) for e in snippet.errors)),
        "search": f"{snippet.recording_id} {snippet.text} {snippet.heard}".lower(),
    }


def _mark(text: str, errors: Iterable[tuple[str, WordRange | None]]) -> list[tuple[str, str | None]]:
    """Return each word with the error type it is marked with, or None."""
    words = text.split()
    marks: list[str | None] = [None] * len(words)
    for type, position in errors:
        if position is not None:
            first, last = position
            marks[first : last + 1] = [type] * (last + 1 - first)
    return list(zip(words, marks, strict=True))


def _clock(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"
