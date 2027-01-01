# snaippets

**Hear what your speech recogniser gets wrong.**

Word error rate summarises recognition errors, but doesn't show the audio behind them or help you understand what caused
them.

snaippets finds recognition errors in long recordings and extracts the sentences containing them. Each snippet combines
the original audio with its reference transcript, the recognised text, and the type and time of every error.

Use the snippets for:

- **Acoustic analysis:** investigate the conditions in which recognition fails, by listening or with your own
  measurements.
- **Training and refinement:** build collections of real-world recognition failures, linked to their audio and reference
  transcripts, for fine-tuning and targeted model improvement. Use recordings that are not part of your test set.
- **Evaluation:** inspect the errors behind an error rate, and run another model on the same recordings to see which
  sentences it still gets wrong.

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). Runs locally on Linux and on Macs with Apple
silicon (macOS 14 or newer).

```bash
git clone https://github.com/pressplay-music/snaippets.git
cd snaippets
scripts/setup.sh        # installs packages, downloads two example calls

uv run snaippets --audio examples/data/recordings --transcripts examples/data/transcripts --out report
```

The first run downloads the Whisper model `small.en` (about 0.5 GB). Then open `report/index.html`:

```text
report/
  index.html       error rates, and every snippet with both texts, marked errors and a player
  snippets/        one WAV file per sentence, with unmodified samples
  metadata.jsonl   texts, errors and times of each snippet, in the Hugging Face audio folder format
  summary.json     error rates, settings and versions
```

Every recognition error has one of three types: `replaced` (a different word was recognised), `missing` (the word was
not recognised) or `invented` (a word was recognised that is not in the reference transcript).

![Two entries of a report. In the first, the word "outperformed" is missing. In the second, "Star" was heard as "Store".](docs/report.png)

*Two entries of a report. Text from [Earnings-21](https://github.com/revdotcom/speech-datasets) by Rev, CC BY-SA 4.0.*

## Use the snippets as a dataset

The HTML page is for exploring errors and listening to them. `metadata.jsonl` links each audio snippet to its reference
transcript, recognised text and error annotations. Together with the WAV files, it provides the basis for further
analysis and dataset creation. This is the second entry from above, shortened:

```json
{
  "original_file_name": "snippets/0048_original.wav",
  "text": "To ask a question, you will need to press Star 1 on your telephone keypad.",
  "heard_original": "To ask a question, you will need to press Store 1 on your telephone keypad.",
  "errors": [{"type": "replaced", "expected": "star", "heard_original": "store", "start": 841.38, "end": 841.82}],
  "snippet_start": 838.71,
  "snippet_end": 844.84
}
```

`text` is the reference transcript and `heard_original` the recognised text. All times are in seconds from the start of
the recording.

To load the snippets with the Hugging Face library, install `datasets[audio]`, which includes PyTorch and torchcodec, and
[FFmpeg](https://ffmpeg.org/download.html), which torchcodec needs:

```python
from datasets import load_dataset

snippets = load_dataset("audiofolder", data_dir="report", split="train")
```

## Use your own recordings

A recording and its reference transcript need the same name, for example `call_01.wav` and `call_01.txt`. WAV, FLAC,
MP3, OGG and AIFF are supported. `uv run snaippets --help` lists all options.

## How it works

1. **Check** all recordings and reference transcripts before the slow part starts
   ([inputs.py](src/snaippets/inputs.py)).
2. **Transcribe** each recording with a time for every word, and store the result for the next run
   ([recogniser.py](src/snaippets/recogniser.py), [cache.py](src/snaippets/cache.py)).
3. **Compare** the normalised words of the reference transcript and the recognised text, and classify the differences
   ([text.py](src/snaippets/text.py), [compare.py](src/snaippets/compare.py)).
4. **Extract** each sentence with an error. Missing words have no time, so it is estimated from the words around them
   ([snippets.py](src/snaippets/snippets.py)).
5. **Report** the snippets as a web page and as a dataset ([report.py](src/snaippets/report.py)).

[pipeline.py](src/snaippets/pipeline.py) connects these steps.

## Choose a model

`--model` selects the Whisper model. The default is `small.en`. It accepts:

- a name, such as `tiny.en`, `medium.en` or `large-v3-turbo`,
- the ID of a model on Hugging Face, such as `Systran/faster-whisper-large-v3`,
- a folder with your own model, for example a fine-tuned one: `--model path/to/my-model`.

Models from Hugging Face and your own must be in the CTranslate2 format. faster-whisper explains [how to convert a
model](https://github.com/SYSTRAN/faster-whisper#model-conversion). For models other than Whisper, see [Use your own
model or chain](#use-your-own-model-or-chain).

## Transcription cache

The recognised text and its word times are stored in `~/.cache/snaippets`, so a second run with other settings, such as
`--padding`, takes only seconds. A recording is transcribed again if its audio or the model changes. You can delete the
folder at any time, or use `--no-cache` to neither read nor store results.

## Mistakes in the reference transcript

If the reference transcript is wrong, correctly recognised words count as recognition errors. With `--check-reference`,
a second, larger model transcribes the recordings as well (`large-v3-turbo`, about 1.6 GB). Errors that both models
share are excluded and listed separately. This is only a heuristic: some shared errors are real recognition errors, so
the lower rate is not the true error rate.

## Use your own model or chain

snaippets does not depend on Whisper: it only needs recognised words with their times. Any other model, a cloud service
or a complete chain, for example noise reduction, voice activity detection and recognition, can be connected with a
small class:

```python
from pathlib import Path
from snaippets.pipeline import run
from snaippets.recogniser import Transcript, Word


class MyChain:
    # Everything that can change the result. Stored results are reused as long as this stays the same.
    identity = {"model": "denoiser 1.2 + recogniser 3.0"}

    def transcribe(self, samples, sample_rate):  # mono audio at its original sample rate
        words = [Word(text, start, end, None) for text, start, end in my_chain(samples, sample_rate)]
        return Transcript(" ".join(word.text for word in words), tuple(words))


# Without cache_dir, results are not stored.
run(Path("recordings"), Path("transcripts"), Path("report"), MyChain(), cache_dir=Path("cache"))
```

The chain is then evaluated as a whole, with the same snippets and report. Planned for later versions:

- comparing recordings before and after processing, and labelling which errors the processing fixed or caused,
- chains that are configured in a file, without writing code,
- additional labels for each snippet, such as the speaker or the type of noise,
- more languages.

## Limits of version 0.1

- **Language:** English only.
- **Reference transcript:** required, and it should contain punctuation. Without it, recordings are divided at pauses.
- **Snippet boundaries:** cuts depend on the word times of the recogniser. If the first or last word of a sentence was
  not recognised, the cut is an estimate.
- **Error rates:** not directly comparable with published ones. Repeated and broken-off words ("I, I will") that the
  recogniser leaves out and differences in spacing are not counted.
- **Selection bias:** only sentences with recognition errors are extracted, so an error rate measured on them is not
  representative of other recordings. Never use snippets from your test set for training or fine-tuning: doing so
  compromises its independence as an evaluation set.

## Further information

The example recordings and transcripts come from
[Earnings-21 and Earnings-22](https://github.com/revdotcom/speech-datasets) by Rev (CC BY-SA 4.0). They are downloaded
separately and are not part of this repository.

snaippets is available under the [MIT licence](LICENSE).

- [AGENTS.md](AGENTS.md): how to work on the code.
- [Initial specification](docs/2026-12-30-initial-spec.md): started before the code, with ideas for later versions. The
  module layout has changed since.
