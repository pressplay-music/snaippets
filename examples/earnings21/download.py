"""Download calls from the Earnings-21 dataset and convert their transcripts to plain text.

Dataset: https://github.com/revdotcom/speech-datasets/tree/main/earnings21 (CC BY-SA 4.0)
Usage:   uv run python examples/earnings21/download.py [CALL_ID ...]
"""

import csv
import sys
import urllib.error
import urllib.request
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/revdotcom/speech-datasets/main/earnings21"
DATA = Path(__file__).parent / "data"
DEFAULT_CALL = "4386541"  # 18 minutes, 5 speakers, 5.5 MB


def to_text(table: str) -> str:
    """Convert a table with one word per line to text, with a blank line at every change of speaker."""
    paragraphs: list[list[str]] = []
    speaker = None
    for row in csv.DictReader(table.splitlines(), delimiter="|", quoting=csv.QUOTE_NONE):
        if row["speaker"] != speaker:
            speaker = row["speaker"]
            paragraphs.append([])
        paragraphs[-1].append(row["token"] + row["punctuation"])
    return "\n\n".join(" ".join(words) for words in paragraphs) + "\n"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        content: bytes = response.read()  # raises IncompleteRead if the connection breaks
    return content


def save(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(content)
    partial.replace(path)


def download(call: str) -> None:
    audio = DATA / "recordings" / f"{call}.mp3"
    transcript = DATA / "transcripts" / f"{call}.txt"
    if audio.exists() and transcript.exists():
        print(f"{call}: already present")
        return
    print(f"{call}: downloading")
    if not transcript.exists():
        table = fetch(f"{SOURCE}/transcripts/nlp_references/{call}.nlp").decode("utf-8")
        save(transcript, to_text(table).encode("utf-8"))
    if not audio.exists():
        save(audio, fetch(f"{SOURCE}/media/{call}.mp3"))


if __name__ == "__main__":
    for call in sys.argv[1:] or [DEFAULT_CALL]:
        try:
            download(call)
        except (urllib.error.URLError, OSError) as error:
            sys.exit(f"{call}: download failed ({error})")
    print(f"Files are in {DATA}")
