# snaippets: specification

Date: 2026-12-31. Status: initial specification, written before the code.

This is the technical specification for version 0.1. The ordered tasks derived from it are in the
[implementation plan](2026-12-31-implementation-plan.md).

**Fixed:** the purpose and goals (1, 2), the required input (7), the labelling rules (8.4) and the content of
the output (9). Changing these needs a decision by the project owner.

**Expected to change:** module layout, internal data types, default values and library choices. They are a
starting point, not based on a running prototype. Update this document when implementation shows something
better.

### Scope of version 0.1

Decided by the project owner on 2026-12-31: version 0.1 is a small, complete tool. The following parts of this
document describe **version 0.2 or later** and are not implemented in 0.1:

- the enhanced version of a recording: `--enhanced`, the labels in 8.4, and every `enhanced` or `effect` field in 4 and 9
- the configuration file and loading a custom backend by name (5). Settings are command line options; a custom
  recogniser can be passed to `snaippets.pipeline.run` from Python
- `--all-sentences`, `--overwrite` and `--config` (6). A non-empty output folder is always rejected
- extraction of several recordings in parallel (8.7)
- the skill in 14 and the configurable chains in 15

The names `heard_original` and `original_file_name` are used from the start, so adding the enhanced version does not
change existing fields.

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
  sentences.py    calls sentencex, links sentences to reference words
  normalise.py    calls whisper-normalizer, links tokens to source words
  compare.py      alignment, error types, positions, labels
  reference_check.py   optional exclusion of likely mistakes in the reference
  extract.py      snippet boundaries, cutting, writing
  report.py       metadata, summary, HTML
  templates/index.html.j2   Jinja2 template: layout of the HTML page, filled with data by report.py
```

The layout is a starting point. Modules may be merged or split during implementation.

Python 3.11 or newer. Runtime dependencies: `faster-whisper`, `jiwer`, `whisper-normalizer`, `numpy`,
`soundfile`, `soxr`, `sentencex`, `jinja2`. `datasets` is a test dependency only. Text normalisation, word alignment
and sentence splitting come from these libraries and are not reimplemented.

## 4. Data types

Initial types; all times are seconds from the start of the file. `Word` mirrors the word objects that
`faster-whisper` returns. The backend converts them, so other recognisers can be supported.

```python
@dataclass(frozen=True)
class Recording:
    id: str  # relative path without extension, "/" separators
    reference: str
    audio: dict[str, Path]  # version -> file; "enhanced" only if provided


@dataclass(frozen=True)
class Word:
    text: str  # as returned by the recogniser
    start: float
    end: float
    probability: float | None


@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple[Word, ...]


@dataclass(frozen=True)
class Token:
    text: str  # normalised
    first_word: int  # range of source words, in the reference or the transcript
    last_word: int


@dataclass(frozen=True)
class Sentence:
    index: int
    text: str  # as written in the reference
    first_word: int  # range of reference words
    last_word: int


@dataclass(frozen=True)
class Error:
    sentence: int
    type: str  # "replaced" | "missing" | "invented"
    expected: str | None  # None for invented words
    heard: dict[str, str | None]  # version -> recognised word; None if missing
    effect: str | None  # "fixed" | "broken" | "still_failing"; None without enhanced audio
    start: float
    end: float
    estimated: bool  # True if no version provides a time for the word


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
vad_filter = false              # true: skip parts without speech (Silero, included in faster-whisper)

[snippets]
padding = 0.5                   # maximum audio before and after a sentence, in seconds
max_length = 30.0               # longer sentences are divided

[comparison]
ignore_stutters = true          # do not count repeated and broken-off words that are missing

[reference_check]
enabled = false                 # true: exclude likely mistakes in the reference, see 8.5
model = "large-v3-turbo"        # second model, same backend

[run]
workers = 4                     # parallel recordings during extraction
cache_dir = "~/.cache/snaippets"
```

### Recogniser interface

```python
class Recogniser(Protocol):
    def __init__(self, options: Mapping[str, Any]) -> None: ...
    @property
    def identity(self) -> Mapping[str, str]: ...  # everything that can change the result
    def transcribe(self, samples: np.ndarray, sample_rate: int) -> Transcript: ...  # mono float32
```

Version 0.1 ships one backend. A different Whisper model needs only a changed `model` value. A different engine
needs a class that follows this interface; no change to snaippets is required.

snaippets passes the audio at its original sample rate. Resampling is the task of the backend, because the required
rate depends on the model. Whisper only accepts 16 kHz, so the `faster-whisper` backend resamples with `soxr`. Snippets
are always cut from the source file at its original rate.

The `faster-whisper` backend loads the model once and calls `WhisperModel.transcribe` with `language="en"`,
`temperature=0.0`, `condition_on_previous_text=False`, `word_timestamps=True` and the configured
`beam_size` and `vad_filter`. A single temperature disables the random fallback. Disabling previous-text conditioning
stops one error from influencing later segments. The returned segment generator must be fully consumed.
The backend
appends word pieces that do not start with a space to the previous word, so that "$47" and ".2" become "$47.2".
`identity` contains the package versions of `faster-whisper` and `ctranslate2`, the model, device, compute type
and decoding settings.

## 6. Command line

```
snaippets --audio DIR --transcripts DIR [--enhanced DIR] --out DIR
          [--config FILE] [--model NAME] [--check-reference] [--all-sentences]
          [--overwrite] [--no-cache]
```

`--all-sentences` extracts every sentence instead of only those with an error, for example to divide recordings into a
dataset of single sentences. The recogniser still runs, because its word times determine where to cut. Labels and
error rates are written as usual; sentences without an error have an empty error list.

Progress goes to stderr, the final summary to stdout. Exit codes: `0` success, including runs without errors in
the recognised text; `2` invalid input or configuration; `1` any other error.

## 7. Input

| Folder          | Content                                                                 |
| --------------- | ----------------------------------------------------------------------- |
| `--audio`       | one file per recording, in any format readable by libsndfile            |
| `--transcripts` | one UTF-8 text file per recording, same relative path, extension `.txt` |
| `--enhanced`    | optional; same relative path, sample rate and length as the original    |

The transcript is plain text and should contain punctuation, which is needed to find sentences. Without it, recordings
are divided at pauses (8.7). Text in angle or square brackets, such as `<inaudible>`, marks a
passage without a reliable reference (see 8.3).

Validation reads only file headers and transcripts, collects all problems and reports them together before the
model loads:

- a recording without a transcript, or a transcript that is empty after normalisation
- a file missing in the enhanced folder
- unreadable audio
- an MP3 file whose length is stored wrongly or not at all, because it would be read only in part
- different sample rates, channel counts or lengths between versions of one recording

Transcripts without a recording are ignored and counted in the summary. Versions must be synchronised by the
user. This is documented and not checked.

## 8. Processing

### 8.1 Transcribe

1. Hash the file content and look up the cache.
2. On a miss, read the audio as float32, average all channels and call the recogniser.
3. Store the transcript.

Recordings are transcribed one after another; the backend uses several threads internally. A cache entry is a
JSON file named by the SHA-256 of canonical JSON containing the audio hash, backend name, `identity` and a cache
format version. Entries are written to a temporary file and renamed, so an interrupted run leaves no partial
entry and continues where it stopped. An unreadable entry counts as a miss. `--no-cache` neither reads nor writes
entries.

### 8.2 Split and normalise

1. **Split** the reference into sentences with `sentencex`. It is rule-based, needs no model and handles abbreviations
   and decimal numbers.
2. **Normalise** the reference and the recognised text with `EnglishTextNormalizer(compat="whisper")` from
   `whisper-normalizer`, the rules published with Whisper. Without `compat`, the package applies additional rules of its
   own, and error rates would not be comparable. It handles case, punctuation, contractions, numbers and British or American
   spelling.

Splitting comes first, because normalisation removes punctuation. Normalisation is applied to the whole text,
because numbers can span several words. The number of words can therefore change ("twenty-one" becomes "21"), and
each normalised token must be linked back to the source words it came from:

1. Normalise the full text to get the tokens used for comparison.
2. Normalise every source word separately and remember its origin.
3. Align both token lists. Matching tokens take the source word directly. In a section that differs, its tokens
   share the range of all source words in that section. Source words without a token of their own belong to the token
   before them: "five dollars" becomes "$5", and "dollars" must not be lost when the audio is cut.

Two differences remain after normalisation and are removed on both sides: currency and percent signs, and tokens
without any letter or digit.

For recognised text, the source words provide the time and probability. For the reference, they provide the
sentence. Words are normalised together only within a sentence, in both texts. Otherwise "in 2020. One thing" would
become the number 2021.

### 8.3 Align words

For each recording and version, align the reference tokens with the recognised tokens using `jiwer.process_words`
and map its chunks:

| jiwer chunk  | Error type | `expected`          | `heard`                                   |
| ------------ | ---------- | ------------------- | ----------------------------------------- |
| `equal`      | none       |                     |                                           |
| `substitute` | `replaced` | the reference token | the token at the same offset in the chunk |
| `delete`     | `missing`  | the reference token | null                                      |
| `insert`     | `invented` | null                | the recognised token                      |

**Passages without a reliable reference.** The normaliser removes text in angle, square and round brackets, so speech at this place would
appear as `invented`. The position of each bracket is therefore kept, and invented words directly next to it are
not counted.

**Stutters.** Verbatim references contain repeated and broken-off words ("I, I will", "tw- 2020"), which recognisers
often leave out. A `missing` word is not counted if it is identical to the word directly before or after it in the
reference, or if it ends with a hyphen in the reference. If no copy of a repeated word was recognised, one copy is still
counted as `missing`. This also applies to words that become several tokens, such as "it's, it's". Repetitions invented by the recogniser are counted. The setting
`ignore_stutters = false` disables this rule.

**Different spaces.** Words with the same letters but different spaces, such as "cashflow" and "cash flow", are not an
error. Both are joined before the comparison. Numbers are excluded, because "10 5" is not "105". Other variants, such as
different endings, are counted, because they can be real errors.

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

### 8.5 Exclude likely mistakes in the reference (optional)

If the reference is wrong at some point, a second, better recogniser usually hears the same as the first one. With
`--check-reference`, the original version is therefore also transcribed by a second model and compared with the
reference as described in 8.3. An error is excluded if the second model has the same error: the same type and the same
recognised word at the same position in the reference. The position is the word in the reference, not the token, because
joining words with different spaces (8.3) can change the token numbers of one model. Both models must differ.

- Excluded errors are listed in `excluded.jsonl` and are not deleted. A sentence without any remaining error produces no
  snippet.
- `summary.json` contains the error rates of all errors in `error_rates`, and without the excluded errors in
  `reference_check`. Both use the same number of words.
- The HTML page shows both rates and lists the excluded errors with their sentences.
- The step uses the existing recogniser, cache and comparison. It adds one transcription per recording.

**Result on the two example calls** (`small.en`, checked with `large-v3-turbo`, 2027-01-01): 176 of 320 errors were
excluded and 81 of 147 snippets remained. The word error rate fell from 4.9 % to 2.4 % and from 8.3 % to 3.5 %. Judged by
their context, many excluded errors are mistakes in the reference, such as "cores" for "crores". Some are real errors of
both models, such as "Store 1" for "Star 1".

**Limits.** Words that are so hard that both models make the same mistake are excluded as well. Excluded errors must
therefore not be read as proven mistakes in the reference. The reference is never changed. The step is off by default,
because it needs a second model and removes some real errors.

### 8.6 Locate

| Error                                                                     | Time range                                                                             |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| recognised word exists in the original (`replaced`, `invented`, `broken`) | time of this word                                                                      |
| `missing` in the original, recognised in the enhanced version             | time in the enhanced version                                                           |
| `missing` in every version                                                | an equal share of the gap between the recognised words around it; `estimated`          |

The gap lasts from the end of the previous recognised word to the start of the next one. Consecutive missing words
divide it evenly, so that two sentences with missing words on both sides of their boundary do not overlap. At the start
or end of a recording, the file boundary replaces the absent neighbour. Word times that overlap or run backwards are
corrected first, so that they never decrease.

The start of a sentence is the start of its first word, its end the end of its last word. The same rules apply if
one of these words was not recognised. An invented word belongs to the sentence of the neighbouring word that is
closer in time. The range of a sentence is extended to include its invented words. Otherwise a word invented during a
pause could lie outside the snippet that reports it.

### 8.7 Extract

Every sentence with at least one error becomes one snippet, regardless of the number of errors. With `--all-sentences`,
every sentence becomes a snippet.

The word times provide the gap between two sentences: from the end of the last word to the start of the next one. The
cut lies in the middle of this gap, but at most `padding` away from the sentence. If there is no gap, the cut lies
between the two words. The audio itself is not analysed.

At the start and end of a recording, the file boundary limits the snippet. The same first and last sample are used for
every version.

- **Sentences longer than `max_length`** are divided at the longest pause between two words until every part is short
  enough, including the padding. Equal pauses are decided by the distance to the middle. A single word is never divided,
  even if the gap it lies in is longer. The text is divided at the same place. Without `--all-sentences`, only parts with an error are extracted.
  References without punctuation are handled by the same rule.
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
  excluded.jsonl       only with --check-reference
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

- **Mistakes in the reference** are indistinguishable from recognition errors without the optional check in 8.5, and the
  check is not reliable in every case. The better the recogniser, the larger
  their share can become. Users have to check the snippets before drawing conclusions from them.
- **Boundaries are approximate.** They depend on the word times of the recogniser. If two
  sentences follow each other without a pause, a word can be cut slightly. An error in the first or last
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

A second example comes from [Earnings-22](https://github.com/revdotcom/speech-datasets/tree/main/earnings22), a dataset of
accented English with the same licence and nearly the same format: call `4481221` of an Indian company, 21 minutes, 4.9 MB.
With `small.en`, its word error rate is 8.3 %, compared with 4.9 % for the first call.

No audio from the dataset is published or committed. The README links to the dataset, credits it and reports the
measured result.

**Check before implementation (done on 2026-12-31).** The call above was processed with a throwaway script, using
`mlx-whisper` with the model `small.en`.

- **Boundaries:** in a random sample of 20 snippets, the recognised text of every snippet began and ended with the
  correct sentence. This was compared as text, not by listening.
- **Errors:** most were not clear recognition errors. An estimate for the 20 snippets, based on a second transcription
  by a larger model: 7 recognition errors, 6 mistakes in the reference, 4 stutters or spelling variants, 3 unclear.

This check used `mlx-whisper`, while the tool uses `faster-whisper`. It was repeated with the finished tool on 2027-01-01,
again with `small.en`, which gave 68 snippets and a word error rate of 5.3 %. All 68 were recognised again and compared
with their reference text. Most differences at the beginning or end were the recognition error itself. At one cut, between
snippets 0053 and 0054, both sides contained an extra word. 17 of the 136 cuts are at a loud point, less than 10 dB below
the average level of the snippet. Each of them has a quiet point within 0.25 s.

Consequence: the rules for signs and stutters in 8.2 and 8.3 and the optional check in 8.5 were added. A first test of
8.5 on the same 20 snippets left 8, of which 6 contain a recognition error, and wrongly excluded one. This number is
optimistic, because the larger model was also used for the estimate above.

## 12. Tests

| Area            | Cases                                                                                                                                                                                    |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Configuration   | precedence, unknown keys, invalid values, custom backend path                                                                                                                            |
| Input           | every validation rule; several problems reported in one run; stereo files                                                                                                                |
| Sentences       | link from sentences to reference words, missing punctuation                                                                                                                              |
| Normalisation   | link to source words when the word count grows, shrinks or stays equal                                                                                                                   |
| Comparison      | every error type; passages in brackets; repeated and broken-off words, with and without `ignore_stutters`; currency and percent signs; empty transcript                                  |
| Labels          | every row of the label table; invented words in either version                                                                                                                           |
| Reference check | same error in both models, different errors, partly excluded sentence, error rates with and without excluded errors                                                                      |
| Position        | missing word between, before and after recognised words; time from the enhanced version                                                                                                  |
| Extraction      | gap larger and smaller than the padding, no gap, `--all-sentences`, file boundaries, several errors in one sentence, division of long sentences, `no_position`, sample-identical content |
| Cache           | second run without recogniser calls; changed audio or options cause a miss                                                                                                               |
| Output          | `load_dataset("audiofolder", ...)` returns all audio columns (without PyTorch, which `datasets` needs to decode them); HTML escaping; non-empty output folder                              |
| End to end      | fake recogniser with and without enhanced audio, and without errors                                                                                                                      |

Tests use generated audio and need no network or model. One test with the real model is marked `slow` and excluded by
default. Formatting, linting, type checks and fast tests run in CI on Linux and macOS.

### Acceptance

- Following the README on a clean machine installs the tool and reproduces the example.
- All tests pass, including the slow one.
- At least ten snippets per error type have been checked: the sentence is complete, matches its reference text and
  contains the error.
- Every number in the README comes from a saved `summary.json`.

## 13. Decisions left to the implementer

Command-line and test libraries, linting and type-checking tools, page styling, log wording, and internal helper functions.

## 14. Documentation and agent support

- `README.md`: purpose, installation, quick start, example result, limits.
- `AGENTS.md`: commands, structure, test rules and design limits. `CLAUDE.md` only imports it.
- Skill `analyse-snippets` in `.claude/skills/`: runs the tool, groups errors and proposes causes to check. It must
  not present a proposed cause as proven. It is finished once it has been tried on the example report.
- A second skill is added only if a repeated task appears during implementation.

Licence: MIT.

## 15. Processing chains

A voice application rarely consists of a single model. Before and after speech recognition, there are usually further
steps. Version 0.1 is implemented and tested with one recogniser, but it does not assume that this is all there is.

### Common steps

| Step                               | Purpose                              | Effect on snaippets                 |
| ---------------------------------- | ------------------------------------ | ----------------------------------- |
| voice activity detection           | find parts with speech, skip silence | changes the recognised text         |
| speech enhancement                 | reduce noise and reverberation       | changes the recognised text         |
| language detection                 | select the model or language         | changes the recognised text         |
| punctuation and number formatting  | make the text readable               | mostly removed by the normalisation |
| speaker recognition (diarisation)  | who speaks when                      | describes the audio                 |
| noise or scene classification      | what kind of background is present   | describes the audio                 |
| noise and reverberation estimation | how strong the degradation is        | describes the audio                 |

There are two kinds, and they need different support:

- **Steps that change the recognised text** belong to the system under test. Its errors are the errors of the whole
  chain.
- **Steps that describe the audio** do not change the result. They can add labels, such as "errors per speaker" or "errors
  per type of noise".

### Possible in version 0.1

- **Any chain as a backend.** snaippets only needs words with times. A class that follows the recogniser interface (5) can
  call several models or an external service and return the final result. `identity` must name every step and its version,
  so that the cache stays correct.
- **Voice activity detection** through `vad_filter` in the `faster-whisper` backend.
- **Speech enhancement** as a finished folder of files (`--enhanced`).

### Planned

A chain configured without writing code, for example:

```toml
[[chain]]                       # changes the recognised text, applied in this order
step = "voice-activity"
backend = "silero"

[[chain]]
step = "recogniser"
backend = "faster-whisper"

[[describe]]                    # adds labels to each snippet
step = "speaker"
backend = "package.module:ClassName"
```

- Labels from `describe` steps are stored in a field `annotations` per snippet in `metadata.jsonl`, and error rates are
  reported per label.
- The labels `fixed`, `broken` and `still_failing` compare two versions of the audio today. The same comparison works for
  two chains and shows what a single step contributes.

snaippets evaluates a chain as a whole. It does not decide which step caused an error. This requires a comparison of two
chains that differ in one step.

## 16. Later versions

- **Comparison with clean recordings.** Words that are correct in a clean version and wrong in the original were
  lost because of the degradation. This adds a version `clean` and one label, and needs a different dataset.
- **Acoustic description.** Measure noise, bandwidth and reverberation per snippet, using room impulse responses
  where they are known.
- **Configurable processing chains** as described in 15.
- **More precise cuts** between sentences without a clear pause, based on the audio instead of the word times alone.
- **Exact word times** through forced alignment, which finds the position of known words in the audio. This would also
  allow dividing recordings into sentences without recognition.
- Check labels for stability by transcribing slightly altered copies.
- Further recogniser backends and languages.

Versions are stored by name (`audio: dict[str, Path]`), so a further version does not change the data types.
