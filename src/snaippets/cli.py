"""The snaippets command."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

from snaippets.inputs import InputError
from snaippets.pipeline import run
from snaippets.recogniser import FasterWhisper

CACHE = "~/.cache/snaippets"


def main(arguments: Sequence[str] | None = None) -> int:
    """Return 0 on success, 2 for invalid input or options, and 1 for any other error."""
    options = _parser().parse_args(arguments)
    try:
        summary = run(
            options.audio,
            options.transcripts,
            options.out,
            FasterWhisper(options.model),
            checker=FasterWhisper(options.check_model) if options.check_reference else None,
            padding=options.padding,
            max_length=options.max_length,
            ignore_stutters=not options.count_stutters,
            cache_dir=None if options.no_cache else Path(CACHE).expanduser(),
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
    except InputError as error:
        print(f"{len(error.problems)} problem(s) found:\n{error}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as error:  # unreadable audio, no connection, disk full
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Finished transcripts are kept in the cache.", file=sys.stderr)
        return 1
    print(_describe(summary, options.out))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snaippets",
        description="Extract the sentences a speech recogniser gets wrong from long recordings.",
    )
    parser.add_argument("--audio", type=Path, required=True, metavar="DIR", help="folder with recordings")
    parser.add_argument(
        "--transcripts",
        type=Path,
        required=True,
        metavar="DIR",
        help="folder with one .txt file per recording",
    )
    parser.add_argument("--out", type=Path, required=True, metavar="DIR", help="new folder for the report")
    parser.add_argument(
        "--model", default="small.en", help="Whisper model name or local folder (default: %(default)s)"
    )
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help="exclude errors that a second model makes as well, which are often mistakes in the transcript",
    )
    parser.add_argument(
        "--check-model",
        default="large-v3-turbo",
        metavar="MODEL",
        help="model for --check-reference (default: %(default)s)",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.5,
        metavar="S",
        help="most seconds of audio kept before and after a sentence (default: %(default)s)",
    )
    parser.add_argument(
        "--max-length",
        type=float,
        default=30.0,
        metavar="S",
        help="longer sentences are divided, in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--count-stutters", action="store_true", help="count repeated and broken-off words that are missing"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help=f"do not read or store transcripts in {CACHE}"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('snaippets')}")
    return parser


def _describe(summary: dict[str, Any], out: Path) -> str:
    rates, errors = summary["error_rates"]["total"], summary["errors"]
    lines = [
        f"Word error rate: {rates['wer']:.1%}",
        *(f"  {type:9} {errors[type]:6}  {rates[type]:.1%}" for type in errors),
        f"{summary['snippets']} snippet(s) from {summary['sentences']} sentence(s)",
    ]
    if "reference_check" in summary:
        check = summary["reference_check"]
        rate = check["error_rates"]["total"]["wer"]
        lines.insert(-1, f"{check['excluded']} error(s) excluded by the second model, {rate:.1%} remain")
    if summary["skipped"]:
        lines.append(f"{len(summary['skipped'])} sentence(s) skipped, see summary.json")
    if summary["ignored_transcripts"]:
        lines.append(f"{summary['ignored_transcripts']} transcript(s) without a recording ignored")
    lines.append(f"Report: {out / 'index.html'}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
