"""Download calls from the Earnings-21 and Earnings-22 datasets and convert their transcripts to plain text.

Datasets: https://github.com/revdotcom/speech-datasets (CC BY-SA 4.0)
Usage:    uv run python examples/earnings21/download.py [CALL_ID ...]
          Calls from Earnings-22 are written as earnings22/CALL_ID, for example earnings22/4481221.
"""

import csv
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPOSITORY = "revdotcom/speech-datasets/main"
TEXT = f"https://raw.githubusercontent.com/{REPOSITORY}"
# The audio of Earnings-22 is kept in Git LFS, which has its own address.
AUDIO = {"earnings21": TEXT, "earnings22": f"https://media.githubusercontent.com/media/{REPOSITORY}"}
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
        paragraphs[-1].append((row.get("prepunctuation") or "") + row["token"] + row["punctuation"])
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


def download(name: str) -> None:
    dataset, _, call = name.rpartition("/")
    dataset = dataset or "earnings21"
    if dataset not in AUDIO:
        sys.exit(f"{name}: unknown dataset, expected one of {', '.join(AUDIO)}")
    audio = DATA / "recordings" / f"{call}.mp3"
    transcript = DATA / "transcripts" / f"{call}.txt"
    if audio.exists() and transcript.exists():
        print(f"{call}: already present")
        return
    print(f"{call}: downloading")
    if not transcript.exists():
        table = fetch(f"{TEXT}/{dataset}/transcripts/nlp_references/{call}.nlp").decode("utf-8")
        save(transcript, to_text(table).encode("utf-8"))
    if not audio.exists():
        save(audio, fetch(f"{AUDIO[dataset]}/{dataset}/media/{call}.mp3"))


if __name__ == "__main__":
    for call in sys.argv[1:] or [DEFAULT_CALL]:
        try:
            download(call)
        except (urllib.error.URLError, OSError) as error:
            sys.exit(f"{call}: download failed ({error})")
    print(f"Files are in {DATA}")
