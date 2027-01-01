import numpy as np
import pytest
import soundfile as sf

from snaippets.cache import transcribe_cached
from snaippets.recogniser import Transcript, Word

RESULT = Transcript("Café", (Word("Café", 0.1, 0.5, None),))


class FakeRecogniser:
    def __init__(self, model="a"):
        self.identity = {"model": model}
        self.calls = []

    def transcribe(self, samples, sample_rate):
        self.calls.append((samples, sample_rate))
        return RESULT


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def test_second_call_comes_from_the_cache(tmp_path, cache, write_audio):
    path, recogniser = write_audio(tmp_path / "a.wav"), FakeRecogniser()
    assert transcribe_cached(path, recogniser, cache) == (RESULT, False)
    assert transcribe_cached(path, recogniser, cache) == (RESULT, True)
    assert len(recogniser.calls) == 1


def test_renamed_audio_is_a_hit(tmp_path, cache, write_audio):
    recogniser = FakeRecogniser()
    transcribe_cached(write_audio(tmp_path / "a.wav"), recogniser, cache)
    assert transcribe_cached(write_audio(tmp_path / "b.wav"), recogniser, cache)[1]


def test_changed_audio_or_identity_is_a_miss(tmp_path, cache, write_audio):
    path = write_audio(tmp_path / "a.wav")
    transcribe_cached(path, FakeRecogniser(), cache)
    assert not transcribe_cached(path, FakeRecogniser("b"), cache)[1]
    write_audio(path, seconds=2)
    assert not transcribe_cached(path, FakeRecogniser(), cache)[1]


@pytest.mark.parametrize("content", ["", "{", "[]", '{"text": "x"}', '{"text": "x", "words": [{"bad": 1}]}'])
def test_unreadable_entry_is_a_miss_and_is_replaced(tmp_path, cache, write_audio, content):
    path, recogniser = write_audio(tmp_path / "a.wav"), FakeRecogniser()
    transcribe_cached(path, recogniser, cache)
    (entry,) = cache.iterdir()
    entry.write_text(content)
    assert transcribe_cached(path, recogniser, cache) == (RESULT, False)
    assert transcribe_cached(path, recogniser, cache) == (RESULT, True)


def test_without_cache_nothing_is_written(tmp_path, write_audio):
    path, recogniser = write_audio(tmp_path / "a.wav"), FakeRecogniser()
    transcribe_cached(path, recogniser, None)
    assert transcribe_cached(path, recogniser, None) == (RESULT, False)
    assert list(tmp_path.iterdir()) == [path]


def test_recogniser_gets_mono_float32_at_the_original_rate(tmp_path, write_audio):
    path, recogniser = write_audio(tmp_path / "a.wav", seconds=130, rate=8000, channels=2), FakeRecogniser()
    transcribe_cached(path, recogniser, None)
    samples, rate = recogniser.calls[0]
    assert rate == 8000
    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples, sf.read(path)[0].mean(axis=1), atol=1e-6)


def test_mp3_is_read_without_decoder_errors(bursts, decode, monkeypatch, capfd):
    monkeypatch.setattr("snaippets.audio.BLOCK_SECONDS", 1)
    recogniser = FakeRecogniser()
    transcribe_cached(bursts, recogniser, None)
    assert capfd.readouterr().err == ""
    np.testing.assert_array_equal(recogniser.calls[0][0], decode(bursts))


def test_reading_stops_at_the_real_end_when_the_header_promises_more(tmp_path, write_audio, monkeypatch):
    """The length in an MP3 header can be an estimate, slightly longer than the audio."""
    path, recogniser = write_audio(tmp_path / "a.wav", seconds=1), FakeRecogniser()
    monkeypatch.setattr(sf.SoundFile, "frames", property(lambda file: 16105))
    transcribe_cached(path, recogniser, None)
    assert len(recogniser.calls[0][0]) == 16000


def test_damaged_audio_is_reported_with_its_name(tmp_path, write_audio):
    path = write_audio(tmp_path / "damaged.flac", seconds=5)
    path.write_bytes(path.read_bytes()[:40000])
    with pytest.raises(OSError, match="damaged.flac"):
        transcribe_cached(path, FakeRecogniser(), None)


def test_words_with_spaces_are_divided_and_empty_ones_dropped(tmp_path, write_audio):
    class Phrases(FakeRecogniser):
        def transcribe(self, samples, sample_rate):
            return Transcript(
                "New York City",
                (Word("New York", 1, 2, 0.5), Word(" ", 2, 2, None), Word("City", 2, 3, None)),
            )

    transcript, _ = transcribe_cached(write_audio(tmp_path / "a.wav"), Phrases(), None)
    expected = (Word("New", 1, 1.5, 0.5), Word("York", 1.5, 2, 0.5), Word("City", 2, 3, None))
    assert transcript.words == expected
