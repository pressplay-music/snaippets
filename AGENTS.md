# Working on snaippets

snaippets cuts the sentences a speech recogniser gets wrong out of long recordings.

`docs/2026-12-30-initial-spec.md` describes version 0.1. Do not change it for later versions: each new version gets its own
specification in `docs/`.

## Commands

```
scripts/setup.sh                              install packages, download the example calls
uv run pytest                                 fast tests, no network or model
uv run pytest -m slow                         test with a real model (downloads tiny.en, about 75 MB)
uv run ruff check && uv run ruff format       lint and format
uv run mypy src                               type check
```

## Structure

`pipeline.run` connects the steps, and `cli.py` is a thin layer above it. In the order they are used:

| Module          | Task                                                                          |
| --------------- | ----------------------------------------------------------------------------- |
| `inputs.py`     | find recordings and transcripts, report all problems together                 |
| `audio.py`      | read recordings from start to end without jumping                             |
| `recogniser.py` | `Recogniser` protocol and the faster-whisper backend                          |
| `cache.py`      | store transcripts by audio content and recogniser identity                    |
| `text.py`       | split sentences, normalise words, link them to their source                   |
| `compare.py`    | align texts, classify errors, calculate rates. Needs no audio and no model    |
| `snippets.py`   | calculate the time range of each sentence and cut the audio                   |
| `report.py`     | metadata, summary and HTML page                                               |

## Rules

- Write the test first. Tests use generated audio and a fake recogniser. Anything that needs a model is marked `slow`.
- Only `recogniser.py` may know a speech-to-text library.
- Everything that can change a transcript belongs into `Recogniser.identity`, because it is the cache key.
- Never resample, scale or fade the samples of a snippet.
- Read audio with `SequentialFile`. Jumping in an MP3, which soundfile does after every read, changes the samples.
- Never overwrite an existing output folder. Write to a temporary folder and rename it at the end.
- Use the libraries for normalisation, alignment and sentence splitting. Do not add rules for single words.
- Do not commit audio or transcripts from the datasets. The two sentences in `docs/report.png` are the only exception.

## README

Update `README.md` in the same change as anything a user notices: command line options and defaults, input formats, output
files and their fields, the Python interface (`run`, `Recogniser`), requirements, download sizes and limits.

- Run the commands and code examples that the change affects.
- If the report page looks different, replace `docs/report.png`. Show two entries without error rates and keep the credit.
- Describe only what is implemented. Ideas belong in the list of planned features. Remove them there once they are finished.
- Keep it short, and do not add measured results such as error rates, because they become outdated.
- Write "reference transcript" for the correct text and "recognised text" for the output of the model.
