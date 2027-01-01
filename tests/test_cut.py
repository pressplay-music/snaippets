import numpy as np
import pytest
import soundfile as sf

from snaippets.snippets import Snippet, cut


def snippet(id: str, start: float, end: float) -> Snippet:
    return Snippet(id, "call", "text", "heard", start, end, ())


@pytest.mark.parametrize("extension", ["wav", "flac"])
@pytest.mark.parametrize(("subtype", "dtype"), [("PCM_16", "int16"), ("PCM_24", "int32")])
def test_lossless_samples_are_identical_to_the_source(tmp_path, write_audio, extension, subtype, dtype):
    source = write_audio(tmp_path / f"call.{extension}", seconds=3, rate=22050, channels=2, subtype=subtype)
    cut(source, [snippet("0001", 0.5, 1.25), snippet("0002", 2.0, 3.0)], tmp_path / "snippets")

    original, _ = sf.read(source, dtype=dtype)
    for name, start, end in [("0001", 11025, 27562), ("0002", 44100, 66150)]:
        path = tmp_path / "snippets" / f"{name}_original.wav"
        info = sf.info(path)
        assert (info.format, info.subtype, info.samplerate, info.channels) == ("WAV", subtype, 22050, 2)
        np.testing.assert_array_equal(sf.read(path, dtype=dtype)[0], original[start:end])


def test_float_wav_stays_identical(tmp_path, write_audio):
    source = write_audio(tmp_path / "call.wav", subtype="FLOAT")
    cut(source, [snippet("0001", 0.25, 0.5)], tmp_path / "snippets")
    samples, _ = sf.read(tmp_path / "snippets" / "0001_original.wav", dtype="float32")
    np.testing.assert_array_equal(samples, sf.read(source, dtype="float32")[0][4000:8000])


@pytest.mark.parametrize("extension", ["mp3", "ogg"])
def test_lossy_sources_become_float_wav_from_the_same_position(tmp_path, write_audio, decode, extension):
    source = write_audio(tmp_path / f"call.{extension}", seconds=20, rate=44100)
    cut(source, [snippet("0001", 3.0, 4.0), snippet("0002", 15.5, 16.0)], tmp_path / "snippets")
    decoded = decode(source)
    for name, start, end in [("0001", 3.0, 4.0), ("0002", 15.5, 16.0)]:
        path = tmp_path / "snippets" / f"{name}_original.wav"
        assert sf.info(path).subtype == "FLOAT"
        expected = decoded[int(start * 44100) : int(end * 44100)]
        np.testing.assert_array_equal(sf.read(path, dtype="float32")[0], expected)


def test_mp3_is_cut_without_decoder_errors(tmp_path, bursts, decode, monkeypatch, capfd):
    monkeypatch.setattr("snaippets.audio.BLOCK_SECONDS", 1)
    snippets = [snippet(f"{n:04d}", n / 4 + 0.03, n / 4 + 0.2) for n in range(4, 76)]
    cut(bursts, snippets, tmp_path / "snippets")
    assert capfd.readouterr().err == ""
    decoded = decode(bursts)
    for each in snippets:
        samples, _ = sf.read(tmp_path / "snippets" / f"{each.id}_original.wav", dtype="float32")
        expected = decoded[round(each.start * 16000) : round(each.end * 16000)]
        np.testing.assert_array_equal(samples, expected)


def test_snippets_may_overlap_and_cross_the_blocks_that_are_read(tmp_path, write_audio, monkeypatch):
    monkeypatch.setattr("snaippets.audio.BLOCK_SECONDS", 1)
    source = write_audio(tmp_path / "call.wav", seconds=6, channels=2)
    ranges = [(0.5, 3.5), (1.0, 2.0), (1.5, 1.75), (3.25, 6.0)]
    cut(source, [snippet(f"000{n}", *each) for n, each in enumerate(ranges)], tmp_path / "snippets")
    original, _ = sf.read(source, dtype="int16")
    for n, (start, end) in enumerate(ranges):
        samples, _ = sf.read(tmp_path / "snippets" / f"000{n}_original.wav", dtype="int16")
        np.testing.assert_array_equal(samples, original[int(start * 16000) : int(end * 16000)])


def test_snippet_ends_with_the_file(tmp_path, write_audio):
    source = write_audio(tmp_path / "call.wav", seconds=1)
    cut(source, [snippet("0001", 0.5, 1.01)], tmp_path / "snippets")
    assert sf.info(tmp_path / "snippets" / "0001_original.wav").frames == 8000
