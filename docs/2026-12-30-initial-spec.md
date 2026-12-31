# snaippets

**Extract the sentences a speech recogniser gets wrong from long recordings, as labelled audio snippets
for further analysis.**

> Status: early design. Nothing described here is implemented yet.

## The problem

Evaluating a speech-to-text model produces a word error rate and, with the right tools, a list of wrong
words. Both are text. Analysing the errors requires the matching audio: measuring its noise level or
reverberation, comparing processing methods, or building a test set from it.

An evaluation does not provide this audio. The errors are spread over recordings that last minutes or
hours, and three things are needed to extract them:

- **The position of each error.** Reference transcripts often contain no times. A recogniser returns times
  only for words it recognised, so a missing word has no position.
- **A usable section of audio.** A fixed window around a word cuts through the surrounding speech and has
  no matching reference text.
- **Labels.** Without the type of error and the expected text, a folder of audio files cannot be filtered
  or evaluated.

A test set can contain hundreds of errors, which rules out doing this by hand.

## What it does

snaippets takes long recordings and their reference transcripts. It runs a speech-to-text model, aligns the
result with the reference, and extracts every sentence that contains at least one error.

Each snippet consists of:

- the audio of one complete sentence, with unmodified samples,
- the reference text and the recognised text of this sentence,
- the type, position and expected word of every error in it.

In addition, snaippets reports the word error rate in total, per recording and per error type.

| Error type | Meaning                                            |
| ---------- | -------------------------------------------------- |
| `replaced` | a different word was recognised                    |
| `missing`  | the word was not recognised                        |
| `invented` | a word was recognised that is not in the reference |

### Optional: compare a processed version

A second version of the recordings can be added, for example the output of a speech enhancement model. Each
`replaced` or `missing` word is then also labelled by the effect of the processing:

| Label           | Original | Enhanced |
| --------------- | -------- | -------- |
| `fixed`         | wrong    | correct  |
| `broken`        | correct  | wrong    |
| `still_failing` | wrong    | wrong    |

Every snippet is extracted from both versions, covering the same time range.

## What the snippets are for

- **Acoustic analysis.** Measure noise, reverberation or bandwidth of the affected sentences.
- **Evaluation of enhancement models.** Separate the errors a model repairs from those it introduces.
- **Regression tests.** Check whether a new recogniser still fails on known sentences.
- **Data selection.** Identify conditions that are missing in a training set. Snippets used this way should
  not also serve as evaluation data.

The snippets load as a Hugging Face audio dataset.

## Planned usage

```
snaippets --audio recordings/ --transcripts transcripts/ --out report/

# optional: --enhanced enhanced/
```

A recording and its transcript share a file name, for example `call_01.wav` and `call_01.txt`.

```
report/
  snippets/0012_original.wav
  snippets/0013_original.wav
  metadata.jsonl      texts, errors, labels and positions of each snippet
  summary.json        error rates, settings and versions
  index.html          overview with filters and audio playback
```

See the [specification](docs/2026-12-31-spec.md) for technical details.

## Limits

- A reference transcript is required. Mistakes in it appear as recognition errors, and with a good recogniser they
  can be a considerable share. Check the snippets before drawing conclusions from them.
- Repeated and broken-off words ("I, I will") that the recogniser leaves out are not counted as errors by default.
- Sentences are identified by punctuation. Without punctuation, recordings are divided at pauses.
- Snippet boundaries depend on the word times of the recogniser. If the first or last word of a sentence was
  not recognised, the boundary is an estimate.
- snaippets locates errors. It does not determine their cause.
- Results depend on the speech-to-text model. A word one model misses may be recognised by another.
- Some words are borderline: a tiny change in the audio can flip the result, so single errors can be chance.
- Snippets contain only sentences one model got wrong. An error rate measured on them is not representative.
  Use the full recordings to compare models.
- Files that contain only one sentence gain little, because they are already snippets.

# snaippets: initial specification

Date: 2026-12-30. Status: draft for review.

This is the initial technical specification for version 0.1. An implementation plan with ordered
tasks is derived from it.

**Fixed:** the purpose and goals (1, 2), the required input (7), the labelling rules (8.4) and the
content of the output (9). Changing these needs a decision by the project owner.

**Expected to change:** module layout, internal data types, default values and library choices. They
are a starting point based on reading library documentation and source code, not on a running
prototype. Update this document when implementation shows something better.

## 1. Introduction

### The problem

Speech-to-text models make more mistakes when a recording contains noise, reverberation or
transmission artifacts. To understand why a particular word was lost, you have to examine the audio
at that moment: listen to it, look at its spectrum, and compare it with the undisturbed original.

That audio is not readily available. Evaluating a speech-to-text model produces an error rate and,
with the right tools, a list of wrong words. Both are text. The sound behind a wrong word is still
buried somewhere in a full-length recording. Getting it means finding out when the word was spoken,
cutting out that section, and cutting the same section from the clean original. This is more awkward
when the word is missing from the transcript, because the transcript then gives no position for it.

Doing this by hand is feasible for a few words, but not for a test set with hundreds of errors. If only
a few errors are examined, any conclusion about their acoustic causes rests on a handful of examples.

### What snaippets does

snaippets turns recognition errors into a collection of short audio files. It takes clean recordings,
degraded versions of the same recordings and the correct transcripts. It finds the words that are
recognised in the clean version but lost in the degraded one, and cuts out the affected section from
both. The result is a set of matching clean and degraded snippets that can be listened to, measured
or loaded as a dataset.

A further processed version of the recordings can be added, for example the output of a speech
enhancement model. The snippets then also show which errors the processing repaired, which remained
and which it introduced.

### Which recordings it is for

snaippets is made for **long recordings**: talks, calls, meetings or read texts lasting from about a
minute to hours. Many speech recognition benchmarks consist of single sentences lasting a few seconds.
Those files are already snippets, and cutting them again gains little. The tool still processes them,
but reports when most recordings are shorter than three snippet lengths.

A **clean version of every recording is required**. It exists when speech was recorded in parallel
with a close or studio microphone, when clean speech was replayed and re-recorded in a real room, or
when the degraded version was simulated. Recordings without a clean counterpart cannot be used.

### Terms

| Term      | Meaning                                                                     |
| --------- | --------------------------------------------------------------------------- |
| recording | one continuous audio file, identified by its relative path                  |
| version   | `clean`, `degraded` or `enhanced` audio of a recording                      |
| reference | the correct transcript of a recording                                       |
| failure   | a reference word recognised in the clean version but not in another version |
| snippet   | the same time range cut from every version around one or more failures      |

### Who it is for

- **Audio and speech engineers** who want to find out which acoustic conditions cause recognition
  errors.
- **Engineers building speech datasets** who want real examples of the conditions a recogniser
  struggles with.
- **Developers of enhancement models** who want to hear what their model repairs, misses or damages.

## 2. Goals

1. **Deliver the affected audio.** Every exported error comes with the matching section of each
   version, covering the same time range and containing the unmodified source samples.
2. **Isolate errors caused by the degradation.** Words the recogniser misses even in the clean version
   are counted separately and not exported.
3. **Cover all errors, not a selection.** One command processes a complete test set.
4. **Serve listening and further processing.** Results open in a browser and load as a dataset.
5. **Compare a processed version, if provided.** Each error is labelled as repaired, remaining or
   introduced. The processed audio is read from a folder, so any model or tool can produce it.
6. **Avoid repeated work.** Transcripts are cached; changing snippet settings needs no recogniser.
7. **Run locally** on a laptop, with a configurable speech-to-text model.

### Out of scope for 0.1

Model training, running enhancers, creating degraded audio, naming acoustic causes, multichannel
audio, languages other than English, and correcting time offsets between versions.

## 3. Architecture

```
clean/ degraded/ enhanced/        transcripts.jsonl        config.toml
        |                                |                      |
        +--------------> inputs <--------+----------------------+
                           | Recording[]
                           v
                       transcribe <--> cache      recogniser backend
                           | Transcript per recording and version
                           v
                        compare        (no audio, no model)
                           | WordResult[], Failure[]
                           v
                        extract        (no model)
                           | WAV files, Snippet[]
                           v
                         report        metadata.jsonl, run.json, index.html
```

```
src/snaippets/
  cli.py          argument parsing, exit codes, progress
  config.py       defaults, TOML loading, validation
  inputs.py       file discovery and validation
  recognisers/
    base.py       Recogniser protocol, Word, Transcript
    faster_whisper.py
  transcribe.py   resampling, cache lookup, recogniser calls
  cache.py
  normalise.py    calls whisper-normalizer, links tokens to timed words
  compare.py      alignment, labels, grouping
  extract.py      window calculation, cutting, writing
  report.py       metadata, run summary, HTML
  templates/index.html.j2
```

The layout is a starting point. Modules may be merged or split during implementation.

Python 3.11 or newer. Runtime dependencies: `faster-whisper`, `jiwer`, `whisper-normalizer`, `numpy`,
`soundfile`, `soxr`, `jinja2`. `datasets` is a test dependency only. Text normalisation, word alignment
and word error rate come from these libraries and are not reimplemented.

## 4. Data types

Initial types; all times are seconds from the start of the file. `Word` mirrors the word objects that
`faster-whisper` 1.2 returns (`start`, `end`, `word`, `probability`). The backend converts them, so
other recognisers can be supported.

```python
@dataclass(frozen=True)
class Recording:
    id: str                      # relative path with "/" separators, e.g. "p232/p232_001.wav"
    reference: str
    audio: dict[str, Path]       # version -> file; "enhanced" only if provided

@dataclass(frozen=True)
class Word:
    text: str                    # as returned by the recogniser
    start: float
    end: float
    probability: float | None

@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple[Word, ...]

@dataclass(frozen=True)
class Token:
    text: str                    # normalised
    first_word: int              # range of source words; gives time and probability
    last_word: int

@dataclass(frozen=True)
class WordResult:                # one per normalised reference token
    recording_id: str
    index: int
    expected: str
    outcome: dict[str, str]      # version -> "correct" | "replaced" | "missing"
    heard: dict[str, str | None]
    probability: dict[str, float | None]
    start: float | None          # from the clean transcript; None if not correct there
    end: float | None

@dataclass(frozen=True)
class Failure:                   # one or more neighbouring words with the same label
    recording_id: str
    label: str
    words: tuple[WordResult, ...]
    start: float
    end: float
```

## 5. Configuration

Precedence: command line, then the file given with `--config`, then defaults. Unknown keys and invalid
values are errors. The effective configuration is saved in `run.json`.

```toml
[recogniser]
backend = "faster-whisper"      # or "package.module:ClassName" for a custom backend

[recogniser.options]            # passed to the backend unchanged
model = "small.en"              # model name or local path
device = "auto"
compute_type = "default"
cpu_threads = 0                 # 0 = library default
beam_size = 1

[snippets]
window = 2.0                    # target length in seconds
margin = 0.25                   # minimum audio before and after the failure
merge_gap = 0.5                 # maximum pause between merged failures
labels = ["fixed", "broken", "still_failing", "failed"]

[run]
workers = 4                     # parallel recordings during extraction
cache_dir = "~/.cache/snaippets"
```

### Recogniser interface

```python
class Recogniser(Protocol):
    def __init__(self, options: Mapping[str, Any]) -> None: ...
    @property
    def identity(self) -> Mapping[str, str]: ...   # everything that can change the result
    def transcribe(self, samples: np.ndarray) -> Transcript: ...   # mono float32, 16 kHz
```

Version 0.1 ships one backend. A different Whisper model needs only a changed `model` value. A
different engine needs a class that follows this interface; no change to snaippets is required.

The `faster-whisper` backend loads the model once and calls `WhisperModel.transcribe` with
`language="en"`, `temperature=0.0`, `condition_on_previous_text=False`, `word_timestamps=True`,
`vad_filter=False` and the configured `beam_size`. A single temperature disables the random fallback.
Disabling previous-text conditioning stops one error from influencing later segments. The returned
segment generator must be fully consumed. `identity` contains the package versions of
`faster-whisper` and `ctranslate2`, the model, device, compute type and decoding settings.

## 6. Command line

```
snaippets --clean DIR --degraded DIR [--enhanced DIR] --transcripts FILE --out DIR
          [--config FILE] [--model NAME] [--window SECONDS] [--overwrite] [--no-cache]
```

Progress goes to stderr, the final summary to stdout. Exit codes: `0` success, including runs without
failures; `2` invalid input or configuration; `1` any other error.

## 7. Input

`transcripts.jsonl` is UTF-8 with one object per line and defines which recordings are processed:

```json
{ "file": "p232_001.wav", "text": "Please call Stella." }
```

`file` is resolved in every audio folder. Any format readable by libsndfile is accepted. Validation
reads only file headers, collects all problems and reports them together before the model loads:

- invalid JSON, missing keys, duplicate `file` values, absolute paths or paths leaving the folder
- a file missing from any provided folder, unreadable audio, or more than one channel
- different sample rates between versions of one recording
- a reference that is empty after normalisation

Audio files without a transcript line are ignored and counted in the summary. Versions must be
synchronised by the user. This is documented and not checked.

## 8. Processing

### 8.1 Transcribe

1. Hash the file content and look up the cache.
2. On a miss, read the audio as float32, resample to 16 kHz with `soxr` and call the recogniser.
3. Store the transcript.

Recordings are transcribed one after another; the backend uses several threads internally. A cache
entry is a JSON file named by the SHA-256 of canonical JSON containing the audio hash, backend name,
`identity` and a cache format version. Entries are written to a temporary file and renamed, so an
interrupted run leaves no partial entry and continues where it stopped. An unreadable entry counts as
a miss. `--no-cache` neither reads nor writes entries.

### 8.2 Normalise

Reference and transcripts are normalised with `EnglishTextNormalizer` from `whisper-normalizer`, the
rules published with Whisper. It handles case, punctuation, contractions, numbers and British or
American spelling: "won't" becomes "will not", and "twenty-one" becomes "21".

It is applied to the whole text, because numbers can span several words. The number of words can
therefore change, and each normalised token must be linked back to the timed words it came from:

1. Normalise the full transcript to get the tokens used for comparison.
2. Normalise every recognised word separately and remember its source word.
3. Align both token lists. Matching tokens take the source word directly. In a section that differs,
   its tokens share the time range of all source words in that section.

In a first check with 2,472 short transcripts, both lists were identical in all but 2 cases.

### 8.3 Align words

For each recording and version, align the reference tokens with the recognised tokens using
`jiwer.process_words`. Map its chunks to outcomes:

| jiwer chunk  | Outcome of the reference token               | `heard`                                   |
| ------------ | -------------------------------------------- | ----------------------------------------- |
| `equal`      | `correct`                                    | the token                                 |
| `substitute` | `replaced`                                   | the token at the same offset in the chunk |
| `delete`     | `missing`                                    | null                                      |
| `insert`     | no reference token; counted as an extra word | not recorded per word                     |

The word error rate per version is the value `jiwer` returns for all recordings together.

### 8.4 Label

| Clean       | Degraded | Enhanced                | Label                          |
| ----------- | -------- | ----------------------- | ------------------------------ |
| not correct | any      | any                     | none; counted as `clean_error` |
| correct     | correct  | correct or not provided | none                           |
| correct     | wrong    | correct                 | `fixed`                        |
| correct     | correct  | wrong                   | `broken`                       |
| correct     | wrong    | wrong                   | `still_failing`                |
| correct     | wrong    | not provided            | `failed`                       |

"Wrong" means `replaced` or `missing`. A labelled word is always correct in the clean version, so its
time range always exists there. This is why clean timestamps are used: a missing word has no position
in the version where it failed.

### 8.5 Group

Go through the labelled words of a recording in reference order. Add a word to the current failure if
it has the same label and starts no more than `merge_gap` after the current failure ends. Otherwise
start a new one. Correct words may lie between merged words; a differently labelled word always ends
the group. Snippets with different labels may overlap in time.

### 8.6 Extract

For a failure from `a` to `b`, with `duration` being the shortest version of the recording:

```python
length = min(max(window, (b - a) + 2 * margin), duration)
start  = clamp((a + b) / 2 - length / 2, 0, duration - length)
first  = round(start * sample_rate)
count  = round(length * sample_rate)       # limited to the available samples
```

At a file boundary the window moves inwards instead of getting shorter. `first` and `count` are
calculated once and used for every version. If `b` lies beyond `duration`, the failure is skipped and
recorded in `run.json` with the reason `outside_audio`.

Samples are copied without resampling, gain changes, fades or dithering. WAV and FLAC sources keep
their sample format, so exported samples are identical to the source. Lossy sources are written as
32-bit float WAV. Each recording is opened once, and recordings are processed in a thread pool.

Snippets are numbered by recording ID, start time and label, before writing begins, so names do not
depend on thread timing. Numbers have at least four digits.

## 9. Output

```
report/
  index.html
  metadata.jsonl       one line per snippet
  run.json
  broken/0012_clean.wav
  broken/0012_degraded.wav
  broken/0012_enhanced.wav
```

### `metadata.jsonl`

Follows the Hugging Face audio folder format, in which every `*_file_name` field becomes an audio
column. Without enhanced audio, the enhanced fields are omitted.

```json
{
  "clean_file_name": "broken/0012_clean.wav",
  "degraded_file_name": "broken/0012_degraded.wav",
  "enhanced_file_name": "broken/0012_enhanced.wav",
  "snippet_id": "0012",
  "label": "broken",
  "recording": "p232_001.wav",
  "expected": "fifteen",
  "heard_degraded": "fifteen",
  "heard_enhanced": "fifty",
  "probability_degraded": 0.71,
  "probability_enhanced": 0.48,
  "failure_start": 1.32,
  "failure_end": 1.78,
  "snippet_start": 0.55,
  "snippet_end": 2.55,
  "sample_rate": 48000,
  "reference": "..."
}
```

The example is wrapped for reading; the file has one object per line, and its values are invented.
`expected` and `heard_*` join the failed words with spaces. `probability_*` is the lowest probability
among them. If every failed word is missing, `heard_*` is an empty string and the probability is null.

### `run.json`

Tool version, effective configuration, recogniser identity, start time, duration per step, cache
hits, number of recordings, word error rate and extra words per version, words and snippets per
label, `clean_error` count, skipped failures with reasons, and the list of files written.

### `index.html`

- Summary with word error rates and counts per label.
- One entry per snippet: label, expected and recognised words, recording, time, and one audio player
  per version. Players use `preload="none"`, so large reports open quickly.
- Filter by label and search by word or recording.
- One file with inline CSS and JavaScript, relative audio paths and no network access. It works when
  opened directly from disk. Jinja2 escaping is enabled for all inserted text.

### Writing the folder

Everything is written to a temporary folder next to the target, which is renamed on success. A
non-empty target is rejected unless `--overwrite` is given. In that case only files listed in the
target's `run.json` are removed; if other files remain, the run stops with an error.

## 10. Known limits

- **Borderline words.** When two words are almost equally likely, a tiny change in the audio can flip
  the result. Some `fixed` and `broken` labels are therefore chance. Probabilities are exported to
  help inspect such cases; how well they reveal them has not been tested.
- Labels describe the configured recogniser, not intelligibility for people.
- Differences the normaliser does not cover, such as "mcdonald" and "macdonald", count as errors.
- Recogniser timestamps are approximate. `margin` absorbs small errors.
- Versions that are not synchronised produce wrong snippets without a warning.

## 11. Example and test data

The tool must be developed and demonstrated with real recordings, not simulated ones. The proposed
dataset is [DAPS](https://zenodo.org/records/4660670) (Device and Produced Speech):

- 20 speakers read 5 texts each. The files inspected so far last about 2.5 to 3 minutes.
- Studio recordings, plus aligned recordings of the same speech made with a tablet or smartphone in
  real rooms: offices, conference rooms, a living room, a bedroom and a balcony with heavy traffic.
- The texts read by the speakers are included.
- Licence CC BY-NC 4.0: non-commercial use only. One archive of 16 GB.

**Check before implementation starts.** Transcribe the clean version and two device versions, one
quiet and one noisy, of about ten recordings. Continue with DAPS only if:

1. the texts match what was actually read closely enough to serve as references,
2. clean and device recordings are synchronised closely enough for matching snippets,
3. the device versions contain errors that the clean version does not, in a useful number.

If the check fails, the next candidate is the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/)
(CC BY 4.0): real meetings with synchronised headset and distant microphones. It is harder to use,
because several people speak and headsets pick up other speakers.

`examples/daps/` contains scripts that extract the selected versions, create `transcripts.jsonl` and
run snaippets. Enhancing the device recordings with DeepFilterNet is an optional extra step in its
own environment. Data, models and generated audio are not committed. The README reports the measured
result, names the limits and credits the dataset.

## 12. Tests

| Area          | Cases                                                                                        |
| ------------- | -------------------------------------------------------------------------------------------- |
| Configuration | precedence, unknown keys, invalid values, custom backend path                                |
| Input         | every validation rule; several problems reported in one run                                  |
| Normalisation | link from tokens to timed words when the word count grows, shrinks or stays equal            |
| Comparison    | every row of the label table; replaced, missing and extra words; empty transcript            |
| Grouping      | gap at and above the limit, correct word in between, label change                            |
| Extraction    | centre, both boundaries, long failure, short file, sample-identical content                  |
| Cache         | second run without recogniser calls; changed audio or options cause a miss                   |
| Output        | `load_dataset("audiofolder", ...)` returns all audio columns; HTML escaping; overwrite rules |
| End to end    | fake recogniser with and without enhanced audio, and without failures                        |

Tests use generated audio and need no network or model. One test with the real model is marked `slow`
and excluded by default. Formatting, linting, type checks and fast tests run in CI on Linux and macOS.

### Acceptance

- The tool has processed recordings of at least two minutes, not only short test files.
- Following the README on a clean machine installs the tool and reproduces the example.
- All tests pass, including the slow one.
- The example report has been opened and at least ten snippets per label have been listened to.
- Every number in the README comes from a saved `run.json`.

## 13. Decisions left to the implementer

Command-line and test libraries, linting and type-checking tools, page styling, log wording, and
internal helper functions.

## 14. Documentation and agent support

- `README.md`: purpose, installation, quick start, example result, limits.
- `AGENTS.md`: commands, structure, test rules and design limits. `CLAUDE.md` only imports it.
- Skill `analyse-snippets` in `.claude/skills/`: runs the tool, groups failures and proposes causes to
  check. For comparison it uses sections of the same recordings that were recognised correctly. It must not present a
  proposed cause as proven. It is finished once it has been tried on the example report.
- A second skill is added only if a repeated task appears during implementation.

Licence: MIT.

## 15. Later versions

- Check labels for stability by transcribing slightly altered copies.
- Export extra words as their own category.
- Export results for every word, including correct ones, if analysis turns out to need them.
- Measure noise, bandwidth and reverberation per snippet and derive descriptions of acoustic
  conditions from them.
- Further recogniser backends and languages.

# snaippets: specification

Date: 2026-12-31. Status: draft for review.

This is the technical specification for version 0.1. An implementation plan with ordered tasks is derived
from it.

**Fixed:** the purpose and goals (1, 2), the required input (7), the labelling rules (8.4) and the content of
the output (9). Changing these needs a decision by the project owner.

**Expected to change:** module layout, internal data types, default values and library choices. They are a
starting point, not based on a running prototype. Update this document when implementation shows something
better.

## 1. Introduction

### The problem

Evaluating a speech-to-text model produces an error rate and, with the right tools, a list of wrong words.
Both are text. Any analysis of the errors needs the matching audio, as separate files with reference text and
labels.

That audio is not readily available. The errors are spread over recordings that last minutes or hours. To
extract them, the position of each error must be known, but reference transcripts often contain no times, and
a recogniser returns no time for a word it did not recognise. A section cut out at a fixed distance around a
word also has no matching reference text, which makes it unsuitable for evaluation.

Doing this by hand is feasible for a few words, but not for a test set with hundreds of errors.

### What snaippets does

snaippets takes long recordings and their reference transcripts. It recognises the speech, aligns the result
with the reference and extracts every sentence that contains an error. The result is a collection of audio
snippets, each with its reference text, the recognised text and labelled errors.

A processed version of the recordings can be added, for example the output of a speech enhancement model. The
labels then also show which errors the processing repaired, which remained and which it introduced.

### Which recordings it is for

snaippets is made for **long recordings**: talks, calls or meetings lasting from about a minute to hours. Files
that contain a single sentence are already snippets. They are processed, but the tool reports when most
recordings contain only one sentence.

A **reference transcript of every recording is required**. A clean version of the recording is not, because it
rarely exists for long recordings.

### Terms

| Term      | Meaning                                                                               |
| --------- | ------------------------------------------------------------------------------------- |
| recording | one continuous audio file, identified by its relative path without the file extension |
| version   | `original` or `enhanced` audio of a recording                                         |
| reference | the correct transcript of a recording                                                 |
| error     | a word that differs between reference and recognised text                             |
| snippet   | the audio of one sentence with at least one error, cut from every version             |

### Who it is for

- **Audio and speech engineers** who analyse the acoustic conditions of recognition errors.
- **Developers of enhancement models** who need to know what their model repairs and what it damages.
- **Engineers building speech datasets** who select or extend data based on observed errors.

## 2. Goals

1. **Extract every affected sentence.** One command processes a complete test set, not a selection.
2. **Produce self-contained snippets.** Each one contains a complete sentence, its reference text and the
   unmodified source samples.
3. **Label every error** by type and, if an enhanced version exists, by the effect of the processing.
4. **Report error rates** in total, per recording and per error type.
5. **Serve further processing.** The snippets load as a dataset and can be filtered by label.
6. **Avoid repeated work.** Transcripts are cached; changing snippet settings needs no recogniser.
7. **Run locally** on a laptop, with a configurable speech-to-text model.

### Out of scope for 0.1

Determining acoustic causes, comparison with clean recordings, model training, running enhancers, creating
degraded audio, recognising finished snippets again, detecting mistakes in the reference, assigning speakers,
separate evaluation of audio channels, languages other than English, and correcting time offsets between versions.

## 3. Architecture

```
recordings/  enhanced/          transcripts/             config.toml
        |                            |                        |
        +-----------> inputs <-------+------------------------+
                        | Recording[]
                        v
                    transcribe <--> cache        recogniser backend
                        | Transcript per recording and version
                        v
                     compare        (no audio, no model)
                        | Sentence[], Error[]
                        v
                     extract        (no model)
                        | WAV files, Snippet[]
                        v
                      report        metadata.jsonl, summary.json, index.html
```

```
src/snaippets/
  cli.py          argument parsing, exit codes, progress
  config.py       defaults, TOML loading, validation
  inputs.py       file discovery and validation
  recognisers/
    base.py       Recogniser protocol, Word, Transcript
    faster_whisper.py
  transcribe.py   resampling, cache lookup, recogniser calls
  cache.py
  sentences.py    splitting the reference into sentences
  normalise.py    calls whisper-normalizer, links tokens to source words
  compare.py      alignment, error types, positions, labels
  extract.py      snippet boundaries, cutting, writing
  report.py       metadata, summary, HTML
  templates/index.html.j2
```

The layout is a starting point. Modules may be merged or split during implementation.

Python 3.11 or newer. Runtime dependencies: `faster-whisper`, `jiwer`, `whisper-normalizer`, `numpy`,
`soundfile`, `soxr`, `jinja2`. `datasets` is a test dependency only. Text normalisation and word alignment come
from these libraries and are not reimplemented.

### Approaches considered

| Approach                             | Advantage                                 | Disadvantage                                                                      |
| ------------------------------------ | ----------------------------------------- | --------------------------------------------------------------------------------- |
| **Recording and reference** (chosen) | works with ordinary test recordings       | cannot separate acoustic errors from difficult words or mistakes in the reference |
| Clean version required               | shows which errors the degradation caused | few long recordings have one                                                      |
| Fixed window around each error       | simple, short snippets                    | cuts through speech, no matching reference text                                   |

## 4. Data types

Initial types; all times are seconds from the start of the file. `Word` mirrors the word objects that
`faster-whisper` returns. The backend converts them, so other recognisers can be supported.

```python
@dataclass(frozen=True)
class Recording:
    id: str                      # relative path without extension, "/" separators
    reference: str
    audio: dict[str, Path]       # version -> file; "enhanced" only if provided

@dataclass(frozen=True)
class Word:
    text: str                    # as returned by the recogniser
    start: float
    end: float
    probability: float | None

@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple[Word, ...]

@dataclass(frozen=True)
class Token:
    text: str                    # normalised
    first_word: int              # range of source words, in the reference or the transcript
    last_word: int

@dataclass(frozen=True)
class Sentence:
    index: int
    text: str                    # as written in the reference
    first_word: int              # range of reference words
    last_word: int

@dataclass(frozen=True)
class Error:
    sentence: int
    type: str                    # "replaced" | "missing" | "invented"
    expected: str | None         # None for invented words
    heard: dict[str, str | None] # version -> recognised word; None if missing
    effect: str | None           # "fixed" | "broken" | "still_failing"; None without enhanced audio
    start: float
    end: float
    estimated: bool              # True if no version provides a time for the word

@dataclass(frozen=True)
class Snippet:
    id: str
    recording_id: str
    text: str
    start: float
    end: float
    errors: tuple[Error, ...]
    audio: dict[str, Path]
```

## 5. Configuration

Precedence: command line, then the file given with `--config`, then defaults. Unknown keys and invalid values
are errors. The effective configuration is saved in `summary.json`.

```toml
[recogniser]
backend = "faster-whisper"      # or "package.module:ClassName" for a custom backend

[recogniser.options]            # passed to the backend unchanged
model = "small.en"              # model name or local path
device = "auto"
compute_type = "default"
cpu_threads = 0                 # 0 = library default
beam_size = 1

[snippets]
padding = 0.5                   # maximum audio before and after a sentence, in seconds
max_length = 30.0               # longer sentences are divided

[comparison]
ignore_stutters = true          # do not count repeated and broken-off words that are missing

[run]
workers = 4                     # parallel recordings during extraction
cache_dir = "~/.cache/snaippets"
```

### Recogniser interface

```python
class Recogniser(Protocol):
    def __init__(self, options: Mapping[str, Any]) -> None: ...
    @property
    def identity(self) -> Mapping[str, str]: ...   # everything that can change the result
    def transcribe(self, samples: np.ndarray) -> Transcript: ...   # mono float32, 16 kHz
```

Version 0.1 ships one backend. A different Whisper model needs only a changed `model` value. A different engine
needs a class that follows this interface; no change to snaippets is required.

The `faster-whisper` backend loads the model once and calls `WhisperModel.transcribe` with `language="en"`,
`temperature=0.0`, `condition_on_previous_text=False`, `word_timestamps=True`, `vad_filter=False` and the
configured `beam_size`. A single temperature disables the random fallback. Disabling previous-text conditioning
stops one error from influencing later segments. The returned segment generator must be fully consumed.
The backend
appends word pieces that do not start with a space to the previous word, so that "$47" and ".2" become "$47.2".
`identity` contains the package versions of `faster-whisper` and `ctranslate2`, the model, device, compute type
and decoding settings.

## 6. Command line

```
snaippets --audio DIR --transcripts DIR [--enhanced DIR] --out DIR
          [--config FILE] [--model NAME] [--overwrite] [--no-cache]
```

Progress goes to stderr, the final summary to stdout. Exit codes: `0` success, including runs without errors in
the recognised text; `2` invalid input or configuration; `1` any other error.

## 7. Input

| Folder          | Content                                                                 |
| --------------- | ----------------------------------------------------------------------- |
| `--audio`       | one file per recording, in any format readable by libsndfile            |
| `--transcripts` | one UTF-8 text file per recording, same relative path, extension `.txt` |
| `--enhanced`    | optional; same relative path, sample rate and length as the original    |

The transcript is plain text with punctuation. Text in angle or square brackets, such as `<inaudible>`, marks a
passage without a reliable reference (see 8.3).

Validation reads only file headers and transcripts, collects all problems and reports them together before the
model loads:

- a recording without a transcript, or a transcript that is empty after normalisation
- a file missing in the enhanced folder
- unreadable audio
- different sample rates, channel counts or lengths between versions of one recording

Transcripts without a recording are ignored and counted in the summary. Versions must be synchronised by the
user. This is documented and not checked.

## 8. Processing

### 8.1 Transcribe

1. Hash the file content and look up the cache.
2. On a miss, read the audio as float32, average all channels, resample to 16 kHz with `soxr` and call the
   recogniser.
3. Store the transcript.

Recordings are transcribed one after another; the backend uses several threads internally. A cache entry is a
JSON file named by the SHA-256 of canonical JSON containing the audio hash, backend name, `identity` and a cache
format version. Entries are written to a temporary file and renamed, so an interrupted run leaves no partial
entry and continues where it stopped. An unreadable entry counts as a miss. `--no-cache` neither reads nor writes
entries.

### 8.2 Split and normalise

1. **Split** the reference into sentences at `.`, `?` and `!`. Abbreviations ("Mr."), decimal numbers ("2.5")
   and initials do not end a sentence.
2. **Normalise** the reference and the recognised text with `EnglishTextNormalizer` from `whisper-normalizer`, the
   rules published with Whisper. It handles case, punctuation, contractions, numbers and British or American
   spelling.

Splitting comes first, because normalisation removes punctuation. Normalisation is applied to the whole text,
because numbers can span several words. The number of words can therefore change ("twenty-one" becomes "21"), and
each normalised token must be linked back to the source words it came from:

1. Normalise the full text to get the tokens used for comparison.
2. Normalise every source word separately and remember its origin.
3. Align both token lists. Matching tokens take the source word directly. In a section that differs, its tokens
   share the range of all source words in that section.

Two differences remain after normalisation and are removed on both sides: currency and percent signs, and tokens
without any letter or digit.

For recognised text, the source words provide the time and probability. For the reference, they provide the
sentence.

### 8.3 Align words

For each recording and version, align the reference tokens with the recognised tokens using `jiwer.process_words`
and map its chunks:

| jiwer chunk  | Error type | `expected`          | `heard`                                   |
| ------------ | ---------- | ------------------- | ----------------------------------------- |
| `equal`      | none       |                     |                                           |
| `substitute` | `replaced` | the reference token | the token at the same offset in the chunk |
| `delete`     | `missing`  | the reference token | null                                      |
| `insert`     | `invented` | null                | the recognised token                      |

**Passages without a reliable reference.** The normaliser removes text in brackets, so speech at this place would
appear as `invented`. The position of each bracket is therefore kept, and invented words directly next to it are
not counted.

**Stutters.** Verbatim references contain repeated and broken-off words ("I, I will", "tw- 2020"), which recognisers
often leave out. A `missing` word is not counted if it is identical to the word directly before or after it in the
reference, or if it ends with a hyphen in the reference. Repetitions invented by the recogniser are counted. The setting
`ignore_stutters = false` disables this rule.

Errors that are not counted produce no snippet. Their number is reported in `summary.json`.

**Error rates.** The rate of an error type is its number divided by the number of reference tokens, without
those that are not counted. The word error
rate is the sum of the three rates.

### 8.4 Label

Every reference token that is wrong in at least one version becomes an error:

| Original | Enhanced                | Label                 |
| -------- | ----------------------- | --------------------- |
| correct  | correct or not provided | none                  |
| wrong    | not provided            | none; error type only |
| wrong    | correct                 | `fixed`               |
| correct  | wrong                   | `broken`              |
| wrong    | wrong                   | `still_failing`       |

"Wrong" means `replaced` or `missing`. The error type is taken from the original version, for `broken` from the
enhanced version.

`invented` words have no reference token that could be compared between versions. They get no such label.
Sentences are extracted for invented words in the original version; for the enhanced version, only their number
is reported.

### 8.5 Locate

| Error                                                                     | Time range                                                                             |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| recognised word exists in the original (`replaced`, `invented`, `broken`) | time of this word                                                                      |
| `missing` in the original, recognised in the enhanced version             | time in the enhanced version                                                           |
| `missing` in every version                                                | from the end of the previous recognised word to the start of the next one; `estimated` |

At the start or end of a recording, the file boundary replaces the absent neighbour.

The start of a sentence is the start of its first word, its end the end of its last word. The same rules apply if
one of these words was not recognised. An invented word belongs to the sentence of the neighbouring word that is
closer in time.

### 8.6 Extract

Every sentence with at least one error becomes one snippet, regardless of the number of errors. For a sentence
from `a` to `b`, with `previous_end` and `next_start` being the boundaries of the neighbouring sentences:

```python
before = min(max(a - previous_end, 0) / 2, padding)
after  = min(max(next_start - b, 0) / 2, padding)
start  = max(a - before, 0)
end    = min(b + after, duration)
first  = round(start * sample_rate)
count  = round((end - start) * sample_rate)     # limited to the available samples
```

The boundary therefore lies in the middle of the gap between two sentences, at most `padding` away from the
sentence. `first` and `count` are calculated once and used for every version.

- **Sentences longer than `max_length`** are divided at their longest pause until every part is short enough. The
  text is divided at the same place. Only parts with an error are extracted. References without punctuation are
  handled by the same rule.
- **Sentences without a position.** If no word of a sentence was recognised and the remaining gap is shorter than
  0.1 s per word, the sentence is skipped and recorded in `summary.json` with the reason `no_position`. In this case,
  reference and recording probably do not match.

All channels of the source are kept. Samples are copied without resampling, gain changes, fades or dithering. WAV and FLAC sources keep their sample
format, so extracted samples are identical to the source. Lossy sources are written as 32-bit float WAV. Each
recording is opened once, and recordings are processed in a thread pool.

Snippets are numbered by recording ID and start time before writing begins, so names do not depend on thread
timing. Numbers have at least four digits.

## 9. Output

```
report/
  index.html
  metadata.jsonl       one line per snippet
  summary.json
  snippets/0012_original.wav
  snippets/0012_enhanced.wav
```

All snippets are in one folder, because a sentence can contain errors of several types.

### `metadata.jsonl`

Follows the Hugging Face audio folder format, in which every `*_file_name` field becomes an audio column. Without
enhanced audio, the enhanced fields are omitted.

```json
{
  "original_file_name": "snippets/0012_original.wav",
  "enhanced_file_name": "snippets/0012_enhanced.wav",
  "snippet_id": "0012",
  "recording": "call_01",
  "text": "It took fifteen minutes to get there.",
  "heard_original": "It took fifty minutes to get there.",
  "heard_enhanced": "It took fifteen minutes to get there.",
  "error_types": ["replaced"],
  "effects": ["fixed"],
  "errors": [
    {
      "type": "replaced",
      "effect": "fixed",
      "expected": "fifteen",
      "heard_original": "fifty",
      "heard_enhanced": "fifteen",
      "start": 312.4,
      "end": 312.9,
      "estimated": false
    }
  ],
  "snippet_start": 311.2,
  "snippet_end": 314.1,
  "sample_rate": 24000
}
```

The example is wrapped for reading; the file has one object per line, and its values are invented. `error_types`
and `effects` list every value that occurs in the snippet once and serve as filters. Times refer to the full
recording.

### `summary.json`

Tool version, effective configuration, recogniser identity, start time, duration per step, cache hits, number of
recordings and sentences, word error rate and rate per error type (in total, per recording and per version),
number of words per effect label, number of errors not counted, number of snippets, skipped sentences with reasons, and the list of files
written.

### `index.html`

- Summary with error rates and counts per label.
- One entry per snippet: labels, reference and recognised text with the errors marked, recording, time, and one
  audio player per version. Players use `preload="none"`, so large reports open quickly.
- Filter by error type and effect, and search by word or recording.
- One file with inline CSS and JavaScript, relative audio paths and no network access. Jinja2 escaping is enabled
  for all inserted text.

### Writing the folder

Everything is written to a temporary folder next to the target, which is renamed on success. A non-empty target
is rejected unless `--overwrite` is given. In that case only files listed in the target's `summary.json` are
removed; if other files remain, the run stops with an error.

## 10. Known limits

- **Mistakes in the reference** are indistinguishable from recognition errors. The better the recogniser, the larger
  their share can become. Users have to check the snippets before drawing conclusions from them.
- **Boundaries are approximate.** They depend on the word times of the recogniser. An error in the first or last
  word of a sentence makes the boundary an estimate.
- **Borderline words.** When two words are almost equally likely, a tiny change in the audio can flip the result.
  Some errors, and some `fixed` and `broken` labels, are therefore chance.
- **Isolated sentences behave differently.** A recogniser may get a sentence right as a snippet that it got wrong
  within the full recording. This is not checked. Users can recognise the snippets again and compare the result
  with `text`.
- **Snippets are a selection.** They contain only sentences one model got wrong, so error rates measured on them
  are not representative.
- **Simultaneous speech.** A plain text has one order of words. If several people speak at once, neither the
  reference nor the recognised text has a defined order, and the alignment becomes unreliable.
- Differences the normaliser does not cover, such as "mcdonald" and "macdonald", count as errors.

## 11. Example and test data

The dataset is [Earnings-21](https://github.com/revdotcom/speech-datasets/tree/main/earnings21):

- 44 real earnings calls from 2020, about 39 hours in total. The shortest last less than 20 minutes, the longest
  more than 90.
- Transcripts with punctuation, capital letters and speaker changes, one text per call.
- MP3 files with sample rates from 11 to 44.1 kHz. Files can be downloaded individually.
- Licence CC BY-SA 4.0.

The transcripts are tables with one word per line. The columns for word times exist but were empty in the three files
inspected so far. A few passages are marked `<inaudible>` or `<unk>`; they are handled as described in 8.3.

`examples/earnings21/` contains a script that downloads selected calls, converts the transcripts to plain text and
runs snaippets. The first example uses call `4386541`: 18 minutes, 5 speakers, 143 sentences, 5.5 MB.

No audio from the dataset is published or committed. The README links to the dataset, credits it and reports the
measured result.

**Check before implementation (done on 2026-12-31).** The call above was processed with a throwaway script, using
`mlx-whisper` with the model `small.en`.

- **Boundaries:** in a random sample of 20 snippets, the recognised text of every snippet began and ended with the
  correct sentence. This was compared as text, not by listening.
- **Errors:** most were not clear recognition errors. An estimate for the 20 snippets, based on a second transcription
  by a larger model: 7 recognition errors, 6 mistakes in the reference, 4 stutters or spelling variants, 3 unclear.

Consequence: the rules for signs and stutters in 8.2 and 8.3 were added. Mistakes in the reference remain a documented
limit (10).

## 12. Tests

| Area          | Cases                                                                                                                                                         |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Configuration | precedence, unknown keys, invalid values, custom backend path                                                                                                 |
| Input         | every validation rule; several problems reported in one run; stereo files                                                                                     |
| Sentences     | abbreviations, decimal numbers, initials, missing punctuation                                                                                                 |
| Normalisation | link to source words when the word count grows, shrinks or stays equal                                                                                        |
| Comparison    | every error type; passages in brackets; repeated and broken-off words, with and without `ignore_stutters`; currency and percent signs; empty transcript       |
| Labels        | every row of the label table; invented words in either version                                                                                                |
| Position      | missing word between, before and after recognised words; time from the enhanced version                                                                       |
| Extraction    | gap larger and smaller than the padding, file boundaries, several errors in one sentence, division of long sentences, `no_position`, sample-identical content |
| Cache         | second run without recogniser calls; changed audio or options cause a miss                                                                                    |
| Output        | `load_dataset("audiofolder", ...)` returns all audio columns; HTML escaping; overwrite rules                                                                  |
| End to end    | fake recogniser with and without enhanced audio, and without errors                                                                                           |

Tests use generated audio and need no network or model. One test with the real model is marked `slow` and excluded by
default. Formatting, linting, type checks and fast tests run in CI on Linux and macOS.

### Acceptance

- Following the README on a clean machine installs the tool and reproduces the example.
- All tests pass, including the slow one.
- At least ten snippets per error type have been checked: the sentence is complete, matches its reference text and
  contains the error.
- Every number in the README comes from a saved `summary.json`.

## 13. Decisions left to the implementer

Command-line and test libraries, linting and type-checking tools, the method of splitting sentences, page styling,
log wording, and internal helper functions.

## 14. Documentation and agent support

- `README.md`: purpose, installation, quick start, example result, limits.
- `AGENTS.md`: commands, structure, test rules and design limits. `CLAUDE.md` only imports it.
- Skill `analyse-snippets` in `.claude/skills/`: runs the tool, groups errors and proposes causes to check. It must
  not present a proposed cause as proven. It is finished once it has been tried on the example report.
- A second skill is added only if a repeated task appears during implementation.

Licence: MIT.

## 15. Later versions

- **Comparison with clean recordings.** Words that are correct in a clean version and wrong in the original were
  lost because of the degradation. This adds a version `clean` and one label, and needs a different dataset.
- **Acoustic description.** Measure noise, bandwidth and reverberation per snippet, using room impulse responses
  where they are known.
- **Mistakes in the reference.** Mark snippets in which a better recogniser disagrees with the reference in the same way.
- Check labels for stability by transcribing slightly altered copies.
- Further recogniser backends and languages.

Versions are stored by name (`audio: dict[str, Path]`), so a further version does not change the data types.
