# snaippets

**Extract the sentences a speech recogniser gets wrong from long recordings, as labelled audio snippets
for further analysis.**

> Status: in development. Checking input files and recognising speech work. Finding errors, extracting snippets and the
> `snaippets` command do not exist yet. See the
> [implementation plan](docs/2026-12-31-implementation-plan.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```
scripts/setup.sh                        # install packages, download an example recording
uv run python scripts/check_inputs.py   # check the input files
uv run pytest                           # run the tests
```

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

### Optional: compare a processed version (planned after 0.1)

A second version of the recordings can be added, for example the output of a speech enhancement model. Each
`replaced` or `missing` word is then also labelled by the effect of the processing:

| Label           | Original | Enhanced |
| --------------- | -------- | -------- |
| `fixed`         | wrong    | correct  |
| `broken`        | correct  | wrong    |
| `still_failing` | wrong    | wrong    |

Every snippet is extracted from both versions, covering the same time range.

### Optional: exclude likely mistakes in the transcript

If the transcript is wrong, a correct result counts as an error. With `--check-reference`, a second, larger model
transcribes the recordings as well. Errors that both models share are excluded and listed separately. Some words that
are difficult for both models are excluded too.

### Optional: extract all sentences (planned after 0.1)

With `--all-sentences`, snaippets divides the complete recordings into sentences, with or without errors.

## What the snippets are for

- **Acoustic analysis.** Measure noise, reverberation or bandwidth of the affected sentences.
- **Evaluation of enhancement models.** Separate the errors a model repairs from those it introduces.
- **Regression tests.** Check whether a new recogniser still fails on known sentences.
- **Data selection.** Identify conditions that are missing in a training set. Snippets used this way should
  not also serve as evaluation data.

The snippets load as a Hugging Face audio dataset.

## Use with a complete processing chain

Speech recognition is usually one step of several, next to voice activity detection, enhancement or speaker recognition.
snaippets starts with a single model, but it only needs recognised words with their times. A complete chain can be
connected through a small Python class and is then evaluated as a whole. Chains that can be configured without code,
and labels such as speaker or type of noise, are planned. See section 15 of the specification.

## Planned usage

```
snaippets --audio recordings/ --transcripts transcripts/ --out report/

# optional: --check-reference
# after 0.1: --enhanced enhanced/  --all-sentences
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

See the [specification](docs/2026-12-30-initial-spec.md) for technical details.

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
