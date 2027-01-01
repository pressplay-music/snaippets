# snaippets 0.1: implementation plan

The order of work for version 0.1. What the tool does is defined in the specification. Finished steps are ticked.

**Goal:** One command turns long recordings and transcripts into labelled audio snippets of every sentence with an error.

**Architecture:** Inputs, transcribe (cached), compare (text only), snippets (times and cutting), report. Only `recogniser.py` knows the model; `pipeline.run` connects the steps.

**Tech stack:** Python 3.11+, uv, faster-whisper, jiwer, whisper-normalizer, sentencex, numpy, soundfile, soxr, jinja2, argparse. Dev: pytest, ruff, mypy, datasets.

**Spec:** [2026-12-30-initial-spec.md](2026-12-30-initial-spec.md)

## Global constraints

- `whisper-normalizer>=1.1.1,<2`, `sentencex>=1.0,<2`, `jiwer>=4,<5`. Licence MIT.
- Tests use generated audio and no network or model, except one marked `slow` and excluded by default.
- Audio samples are never resampled, scaled or faded in snippets.
- Exit codes: 0 success, 2 invalid input or options, 1 any other error. Progress on stderr, summary on stdout.
- Write tests first. Each task ends with `uv run pytest`, `uv run ruff check` and `uv run mypy src` passing.

## Review focus (inputs the spec does not mention)

- `.m4a`, `.mp4`, `.aac`, `.webm` or `.wma` in the audio folder: reported as unsupported, not silently skipped (task 1)
- Transcripts with a BOM or Windows line endings work; invalid UTF-8 is a reported problem (task 1)
- Whisper word times that overlap or have zero length never give a negative range (task 4)
- A silent recording or empty recogniser result: every word is `missing`, no crash (tasks 3 and 6)
- A transcript of the wrong recording: a warning if the error rate exceeds 60 % (task 6)

### Task 1: Project setup and input validation

**Files:** `pyproject.toml`, `LICENSE`, `.gitignore`, `.github/workflows/ci.yml` (Linux and macOS), `src/snaippets/inputs.py`, `tests/conftest.py`, `tests/test_inputs.py`; update the spec with the corrections and the 0.2 list

**Produces:** `Recording(id: str, reference: str, audio: Path)`; `InputError(problems: list[str])`; `load_recordings(audio: Path, transcripts: Path) -> tuple[list[Recording], int]` (the number is ignored transcripts)

- [x] Tests: nested ID is `"a/call_01"`; missing transcript, empty transcript, unreadable audio, unsupported extension and duplicate ID (`x.wav`, `x.mp3`) all appear in one `InputError`; BOM, CRLF and `.WAV` load; an extra transcript is counted
- [x] Implement, reading audio headers only. A transcript with no letters or digits outside brackets counts as empty

### Task 1b: Setup script and example files

**Files:** `scripts/setup.sh`, `scripts/check_inputs.py`, `examples/earnings21/download.py`, `tests/test_example.py`

**Produces:** `to_text(table: str) -> str`, which converts an Earnings-21 transcript table to plain text

- [x] Test the conversion on a small handwritten table: punctuation attached, speaker change becomes a blank line, `<inaudible>` kept
- [x] `setup.sh` installs the packages and downloads the example call, and the speech model with `--models`. Anything already present is not downloaded again
- [x] `check_inputs.py` runs the input check on two folders, by default the example

### Task 2: Recogniser and cache

**Files:** `src/snaippets/recogniser.py`, `src/snaippets/cache.py`, `tests/test_recogniser.py`, `tests/test_cache.py`

**Produces:** `Word(text, start, end, probability)`; `Transcript(text, words)`; protocol `Recogniser` with `identity` and `transcribe(samples, sample_rate) -> Transcript`; `FasterWhisper(model: str)`; `transcribe_cached(path: Path, recogniser: Recogniser, cache_dir: Path | None) -> tuple[Transcript, bool]` (True on a cache hit)

- [x] Tests: the second call does not reach the recogniser; changed audio or `identity` is a miss; a corrupt entry is a miss; `cache_dir=None` writes nothing; `" $47"` followed by `".2"` becomes one word `"$47.2"` with joined times; stereo is averaged
- [x] Implement with the decoding settings from spec section 5, temporary file plus rename, and the model loaded on first use, so a fully cached run never loads it
- [x] Add the `slow` test: `tiny.en` on generated audio returns a `Transcript` without error

### Task 3: Text and comparison

**Files:** `src/snaippets/text.py`, `src/snaippets/compare.py`, `tests/test_text.py`, `tests/test_compare.py`

**Produces:**
- `Token(text, first_word, last_word)`; `Sentence(index, text, first_word, last_word)`
- `split_sentences(reference: str) -> list[Sentence]`; `tokenize(words: Sequence[str]) -> list[Token]`; `bracket_gaps(words, tokens) -> set[int]`
- `Error(type, expected, heard, ref_index, hyp_index)`; for `invented`, `ref_index` is the reference token it was inserted before
- `Comparison(ref, hyp, matches: list[int | None], errors, uncounted: int, counted_words: int)`
- `compare(reference: str, transcript: Transcript, ignore_stutters: bool = True) -> Comparison`; `error_rates(comparisons) -> dict[str, float]` (keys `wer`, `replaced`, `missing`, `invented`)

- [x] Text tests: `"twenty-one"` gives token `21` linked to one word; `"twenty one"` links to two; `"won't"` gives two tokens linked to one word; `"$5"` equals `"5"`; `"Dr. Smith paid 4.5 percent. Then he left."` is two sentences; a blank line always ends a sentence
- [x] Comparison tests: each error type; `"I, I will"` heard as `"I will"` has no error and `uncounted == 1`, but one `missing` with `ignore_stutters=False`; the same for `"tw- 2020"`; speech heard at `<inaudible>` is not counted; empty transcript gives only `missing` and `wer == 1.0`
- [x] Implement. Split at blank lines, then with `sentencex`; assign words by character position. Link tokens as in spec 8.2, align with `jiwer.process_words`. Strip `,.;:?!` before testing for a trailing hyphen

### Task 4: Locate and plan snippets

**Files:** `src/snaippets/snippets.py`, `tests/test_locate.py`

**Produces:** `Span(start, end, estimated)`; `LocatedError(error: Error, span: Span, text_words, heard_words)` (word positions in the texts of the snippet); `Snippet(id, recording_id, text, heard, start, end, errors: tuple[LocatedError, ...])`; `Skipped(recording_id, text, reason)`; `plan_snippets(recording, comparison, transcript, duration, padding=0.5, max_length=30.0, first_number=1) -> tuple[list[Snippet], list[Skipped]]`

- [x] Tests: missing word between, before and after recognised words; two missing words at a sentence break get half the gap each and the snippets do not overlap; an invented word 2 s after its sentence lies inside the snippet; gap of 0.4 s cuts at 0.2 s, gap of 3 s cuts at 0.5 s, gap of 0 cuts between the words; file boundaries; several errors give one snippet; overlapping word times keep `start <= end`; an unrecognised sentence with less than 0.1 s per word is skipped as `no_position`; a 70 s text without punctuation is divided at its longest pauses, each part at most 30 s
- [x] Implement. First make word times non-decreasing. Extend each sentence by its invented words. The cut is `min(end + padding, (end + next_start) / 2)`, mirrored for the start.

### Task 5: Write audio and report

**Files:** `src/snaippets/report.py`, `src/snaippets/templates/index.html.j2`, `tests/test_report.py`; add `cut` to `snippets.py`, `tests/test_cut.py`

**Produces:** `cut(source: Path, snippets: Sequence[Snippet], folder: Path) -> None`; `write_report(folder: Path, snippets: Sequence[Snippet], summary: dict, sample_rates: dict[str, int]) -> None` (one sample rate per recording ID)

- [x] Audio tests: samples and subtype identical to the source for 16-bit and 24-bit WAV and FLAC, stereo included; MP3 snippets are float WAV and match the same range of a full decode within 1e-6, because decoding after a seek rounds differently. The length in an MP3 header can be an estimate, so the last snippet ends at the real end
- [x] Report tests: `load_dataset("audiofolder")` has the column `original`; fields match spec section 9 without the enhanced ones; `<script>` in a transcript is escaped
- [x] Implement. The page shows rates, one entry per snippet with marked errors and a `preload="none"` player, a filter by error type, and search. No network access

### Task 6: Pipeline and command line

**Files:** `src/snaippets/pipeline.py`, `src/snaippets/cli.py`, `tests/test_end_to_end.py`

**Produces:** `run(audio, transcripts, out, recogniser, *, padding=0.5, max_length=30.0, ignore_stutters=True, cache_dir=None, progress=...) -> dict` (the summary)

**Command:** `snaippets --audio DIR --transcripts DIR --out DIR [--model small.en] [--padding 0.5] [--max-length 30] [--count-stutters] [--no-cache]`

- [x] Tests with a fake recogniser: full run with errors; run without errors exits 0 and writes a valid report; silent recording; wrong transcript warns; mostly single-sentence files warn; non-empty `--out` exits 2 and is left untouched; a failure halfway leaves no output folder; IDs are ordered by recording and start time; changing the padding makes no recogniser call
- [x] Implement, writing to a temporary folder beside the target and renaming it at the end

### Task 7: Real example and quality check

No script is needed: `download.py` and the `snaippets` command are enough.

- [x] Run the tool on call `4386541` and repeat the 20-snippet boundary check as text with `faster-whisper`
- [x] Add a second call with accented speech, `4481221` from Earnings-22, and a rule for words that differ only in their spaces
- [ ] Listen to ten snippets per error type (or all, if fewer): complete sentence, matching text, error included. Fix what this shows before continuing

### Task 8: `--check-reference`

**Files:** modify `compare.py`, `pipeline.py`, `cli.py`, `report.py`; `tests/test_reference_check.py`

**Produces:** `shared_errors(first: Comparison, second: Comparison) -> set[int]`: positions in `first.errors` with the same expected and heard word at the same place in `second`; `without(comparison, positions) -> Comparison`, which replaces the `excluded` parameter of `plan_snippets`

- [x] Tests: same error is excluded; a different heard word is kept; a sentence with one of two errors excluded keeps its snippet; `excluded.jsonl` lists the excluded ones; the summary has rates with and without them
- [x] Implement with `large-v3-turbo` by default (`--check-model`), then run it on the example

### Task 9: Make it shareable

**Files:** `README.md`, `AGENTS.md`, `CLAUDE.md` (imports `AGENTS.md` only)

- [ ] README: real install and usage, loading the snippets with `datasets[audio]`, the measured example result from the saved `summary.json`, limits, dataset credit; everything moved to 0.2 is marked as planned
- [ ] Follow the README in a fresh clone and a new environment, then run all tests including `slow`
