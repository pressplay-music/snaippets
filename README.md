# snaippets

**Hear what your speech recogniser gets wrong.**

Evaluating a speech-to-text model gives you an error rate and a list of wrong words, but not the matching audio.
snaippets takes long recordings and their transcripts, recognises the speech, and cuts out every sentence with at least
one error.

Use the snippets to analyse the acoustic conditions of errors, to test whether a new model still fails on known
sentences, or to find out what is missing in a training set.

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). Runs locally on Linux and
on Macs with Apple silicon (macOS 14 or newer).

```
git clone https://github.com/pressplay-music/snaippets.git
cd snaippets
scripts/setup.sh        # installs packages, downloads two example calls

uv run snaippets --audio examples/data/recordings --transcripts examples/data/transcripts --out report
```

The first run downloads the Whisper model `small.en` (about 0.5 GB). Then open `report/index.html`:

```
report/
  index.html       error rates, and every snippet with its text, marked errors and a player
  snippets/        one WAV file per sentence, with unmodified samples
  metadata.jsonl   texts, errors and times of each snippet, in the Hugging Face audio folder format
  summary.json     error rates, settings and versions
```

Every error has a time, the expected word and a type: `replaced` (a different word was recognised), `missing` (the word
was not recognised) or `invented` (a word was recognised that is not in the reference).

![Two entries of a report. In the first, the word "outperformed" is missing. In the second, "Star" was heard as "Store".](docs/report.png)

*Two entries of a report. Text from [Earnings-21](https://github.com/revdotcom/speech-datasets) by Rev, CC BY-SA 4.0.*

For your own recordings, a recording and its transcript need the same name, for example `call_01.wav` and `call_01.txt`.
WAV, FLAC, MP3, OGG and AIFF are supported. `uv run snaippets --help` lists all options.

To load the snippets as a dataset, install `datasets[audio]`, which includes PyTorch and torchcodec, and
[FFmpeg](https://ffmpeg.org/download.html), which torchcodec needs:

```python
from datasets import load_dataset

snippets = load_dataset("audiofolder", data_dir="report", split="train")
```

## How it works

1. **Check** all recordings and transcripts before the slow part starts ([inputs.py](src/snaippets/inputs.py)).
2. **Transcribe** each recording with a time for every word, and store the result for the next run
   ([recogniser.py](src/snaippets/recogniser.py), [cache.py](src/snaippets/cache.py)).
3. **Compare** the normalised words of both texts and classify the differences ([text.py](src/snaippets/text.py),
   [compare.py](src/snaippets/compare.py)).
4. **Cut** each sentence with an error. Missing words have no time, so it is estimated from the words around them
   ([snippets.py](src/snaippets/snippets.py)).
5. **Report** the snippets as a web page and as a dataset ([report.py](src/snaippets/report.py)).

[pipeline.py](src/snaippets/pipeline.py) connects these steps.

## Choose a model

`--model` selects the Whisper model. The default is `small.en`. It accepts:

- a name, such as `tiny.en`, `medium.en` or `large-v3-turbo`,
- the ID of a model on Hugging Face, such as `Systran/faster-whisper-large-v3`,
- a folder with your own model, for example a fine-tuned one: `--model path/to/my-model`.

Models from Hugging Face and your own must be in the CTranslate2 format. faster-whisper explains
[how to convert a model](https://github.com/SYSTRAN/faster-whisper#model-conversion). For models other than Whisper, see
[Use your own model or chain](#use-your-own-model-or-chain).

## Stored transcripts

Transcripts are stored in `~/.cache/snaippets`, so a second run with other settings, such as `--padding`, takes only
seconds. A recording is transcribed again if its audio or the model changes. The stored files contain the recognised
text. You can delete the folder at any time, or use `--no-cache` to neither read nor store transcripts.

## Mistakes in the transcript

If the transcript is wrong, a correct result counts as an error. With `--check-reference`, a second, larger model
transcribes the recordings as well (`large-v3-turbo`, about 1.6 GB). Errors that both models share are excluded and
listed separately. Some of them are real errors, so the lower rate is not the true error rate.

## Use your own model or chain

snaippets does not depend on Whisper: it only needs recognised words with their times. Any other model, a cloud service
or a complete chain, for example noise reduction, voice activity detection and recognition, can be connected with a
small class:

```python
from pathlib import Path
from snaippets.pipeline import run
from snaippets.recogniser import Transcript, Word


class MyChain:
    # Everything that can change the result. Stored transcripts are reused as long as this stays the same.
    identity = {"model": "denoiser 1.2 + recogniser 3.0"}

    def transcribe(self, samples, sample_rate):  # mono audio at its original sample rate
        words = [Word(text, start, end, None) for text, start, end in my_chain(samples, sample_rate)]
        return Transcript(" ".join(word.text for word in words), tuple(words))


# Without cache_dir, transcripts are not stored.
run(Path("recordings"), Path("transcripts"), Path("report"), MyChain(), cache_dir=Path("cache"))
```

The chain is then evaluated as a whole, with the same snippets and report. Planned for later versions:

- comparing recordings before and after processing, and labelling which errors the processing fixed or caused,
- chains that are configured in a file, without writing code,
- additional labels for each snippet, such as the speaker or the type of noise,
- more languages.

## Limits of version 0.1

- **Input:** English only, and a transcript with punctuation is required. Without punctuation, recordings are divided at
  pauses.
- **Cuts** depend on the word times of the recogniser. If the first or last word of a sentence was not recognised, the
  cut is an estimate.
- **Error rates** are not directly comparable with published ones: repeated and broken-off words ("I, I will") that the
  recogniser leaves out and differences in spacing are not counted.
- **Snippets** contain only sentences a model got wrong, so an error rate measured on them is not representative. Do not
  train on snippets from your test set, or its error rate no longer shows how the model performs on new recordings.

## Further information

The examples come from [Earnings-21 and Earnings-22](https://github.com/revdotcom/speech-datasets) by Rev
(CC BY-SA 4.0). Their recordings and transcripts are downloaded and not part of this repository.
snaippets itself is available under the [MIT licence](LICENSE).

- [AGENTS.md](AGENTS.md): how to work on the code.
- [Initial specification](docs/2026-12-30-initial-spec.md): started before the code, with ideas for later versions. The
  module layout has changed since.
