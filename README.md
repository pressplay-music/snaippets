# snaippets

**Hear what your speech recogniser gets wrong.**

Evaluating a speech-to-text model gives you an error rate and a list of wrong words, but not the matching audio. The
errors are spread over recordings that last minutes or hours, and the words a model missed have no position at all.

snaippets takes long recordings and their transcripts, recognises the speech, and cuts out every sentence with at least
one error. Each snippet contains:

- the audio of the complete sentence, with unmodified samples,
- the reference text and the recognised text,
- the type, time and expected word of every error.

| Error type | Meaning                                            |
| ---------- | -------------------------------------------------- |
| `replaced` | a different word was recognised                    |
| `missing`  | the word was not recognised                        |
| `invented` | a word was recognised that is not in the reference |

Use the snippets to analyse the acoustic conditions of errors, to test whether a new model still fails on known
sentences, or to find out what is missing in a training set.

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). Runs locally on Linux and
on Macs with Apple silicon (macOS 14 or newer).

```
git clone https://github.com/pressplay-music/snaippets.git
cd snaippets
scripts/setup.sh        # installs packages, downloads two example calls

uv run snaippets --audio examples/earnings21/data/recordings \
                 --transcripts examples/earnings21/data/transcripts \
                 --out report
```

The first run downloads the Whisper model `small.en` (about 0.5 GB). Then open `report/index.html`:

```
report/
  index.html       error rates, and every snippet with its text, marked errors and a player
  snippets/        one WAV file per sentence
  metadata.jsonl   texts, errors and times of each snippet, in the Hugging Face audio folder format
  summary.json     error rates, settings and versions
```

For your own recordings, a recording and its transcript need the same name, for example `call_01.wav` and `call_01.txt`.
WAV, FLAC, MP3, OGG and AIFF are supported.
`uv run snaippets --help` lists all options, including other Whisper models.

## Mistakes in the transcript

If the transcript is wrong, a correct result counts as an error. With `--check-reference`, a second, larger model
transcribes the recordings as well (`large-v3-turbo`, about 1.6 GB). Errors that both models share are excluded and
listed separately.

Typical cases are misheard technical terms, names and word endings in the transcript. Some errors that both models make are
excluded too, so the lower rate is not the true error rate.

## Use your own model or chain

snaippets is built to be extended. It does not depend on Whisper: it only needs recognised words with their times. Any
other model, a cloud service or a complete chain, for example noise reduction, voice activity detection and recognition,
can be connected with a small class:

```python
from pathlib import Path
from snaippets.pipeline import run
from snaippets.recogniser import Transcript, Word


class MyChain:
    # Everything that can change the result. Stored transcripts are reused as long as this stays the same.
    identity = {"backend": "my-chain", "model": "denoiser 1.2 + recogniser 3.0"}

    def transcribe(self, samples, sample_rate):  # mono audio at its original sample rate
        words = my_recogniser(my_denoiser(samples), sample_rate)
        return Transcript(
            text=" ".join(word.text for word in words),
            words=tuple(Word(word.text, word.start, word.end, None) for word in words),
        )


run(Path("recordings"), Path("transcripts"), Path("report"), MyChain())
```

The chain is then evaluated as a whole, with the same snippets and report. Planned for later versions:

- comparing recordings before and after processing, and labelling which errors the processing fixed or caused,
- chains that are configured in a file, without writing code,
- additional labels for each snippet, such as the speaker or the type of noise,
- more languages.

## Limits of version 0.1

- A transcript is required, and it should contain punctuation. Without it, recordings are divided at pauses.
- English only. Files that contain a single sentence gain little, because they are already snippets.
- Cuts depend on the word times of the recogniser. If the first or last word of a sentence was not recognised, the cut is
  an estimate.
- Repeated and broken-off words ("I, I will") that the recogniser leaves out are not counted by default.
- snaippets locates errors. It does not determine their cause, and single errors can be chance.
- Snippets contain only sentences a model got wrong. An error rate measured on them is not representative.

## Further information

- [Specification](docs/2026-12-30-initial-spec.md): how version 0.1 works in detail, and ideas for later versions.
- [AGENTS.md](AGENTS.md): how to work on the code.

The examples come from [Earnings-21 and Earnings-22](https://github.com/revdotcom/speech-datasets) by Rev
(CC BY-SA 4.0). They are downloaded and not part of this repository. snaippets itself is available under the
[MIT licence](LICENSE).
