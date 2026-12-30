# snaippets

**Find the moments where speech recognition fails, and cut them out as short, comparable audio snippets.**

> Status: early design. Nothing described here is implemented yet.

## What it does

You provide clean recordings, degraded versions of the same recordings, and their transcripts.
snaippets runs a speech-to-text model on the audio, finds the words that were recognised in the
clean version but not in the degraded one, and saves about two seconds of audio around each of them.

You can also provide a third version: the degraded audio after a speech enhancement model has
processed it. Every snippet is then labelled by what the enhancement did:

| Label | Degraded | Enhanced |
|---|---|---|
| `fixed` | wrong | correct |
| `broken` | correct | wrong |
| `still_failing` | wrong | wrong |

Words that are already wrong in the clean recording are set aside, because the degradation did not
cause those errors.

## The problem

Word error rate tells you *how often* recognition fails. It does not tell you *where*, or what the
audio sounded like at that moment. An average can also hide a trade-off: an enhancement model may
repair many words while damaging others that were understood before.

Finding these moments by hand means comparing transcripts, searching for the position in each file
and cutting the audio. That does not scale beyond a handful of recordings.

## Why snippets are useful

- **Listen to the failure.** Two seconds of clean, degraded and enhanced audio side by side are
  quick to compare by ear or in a spectrogram.
- **Analyse the cause.** Because the clean version is known, each snippet can be examined for noise
  level, missing frequency bands, dropouts or processing artifacts.
- **Choose what to simulate or record next.** The snippets show the conditions a model struggles with
  most. That can guide which acoustic scenes deserve more variations in a dataset. Snippets used
  this way should not also serve as evaluation data.
- **Compare model versions.** Running the same recordings through two versions of an enhancement
  model shows which words improved and which got worse.

## Planned usage

```
snaippets --clean clean/ --degraded degraded/ --enhanced enhanced/ \
             --transcripts transcripts.jsonl --out report/
```

```
report/
  broken/0012_clean.wav
  broken/0012_degraded.wav
  broken/0012_enhanced.wav
  metadata.jsonl
  index.html
```

`metadata.jsonl` lists the expected word, the recognised word, the source file, the position and the
label of each snippet. `index.html` lets you listen to all versions side by side in a browser.

See [docs/design.md](docs/design.md) for the full design.

## Limits

- Clean and degraded files must contain the same speech and line up in time.
- Results depend on the speech-to-text model. A word one model misses may be recognised by another.
- Some words are borderline: a tiny change in the audio can flip the result, so single labels can be
  chance.
- A snippet shows where recognition failed. It does not prove why.
- Training models and automatic diagnosis of the acoustic cause are out of scope.
