"""Check whether recordings and transcripts can be used by snaippets. Needs no speech model.

Usage: uv run python scripts/check_inputs.py [RECORDINGS TRANSCRIPTS]
Without folders, the downloaded example is checked.
"""

import sys
from pathlib import Path

import soundfile as sf

from snaippets.inputs import InputError, load_recordings

EXAMPLE = Path(__file__).parent.parent / "examples" / "earnings21" / "data"


def main() -> int:
    if len(sys.argv) not in (1, 3):
        print(__doc__, file=sys.stderr)
        return 2
    folders = sys.argv[1:] or [EXAMPLE / "recordings", EXAMPLE / "transcripts"]
    try:
        recordings, ignored = load_recordings(Path(folders[0]), Path(folders[1]))
    except InputError as error:
        print(f"{len(error.problems)} problem(s) found:\n{error}", file=sys.stderr)
        return 2
    for recording in recordings:
        info = sf.info(recording.audio)
        words = len(recording.reference.split())
        print(f"{recording.id}: {info.duration / 60:.1f} min, {info.samplerate} Hz, {words} words")
    print(f"{len(recordings)} recording(s) ready, {ignored} transcript(s) without a recording")
    return 0


if __name__ == "__main__":
    sys.exit(main())
