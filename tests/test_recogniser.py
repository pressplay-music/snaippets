import numpy as np
import pytest

from snaippets.inputs import InputError
from snaippets.recogniser import FasterWhisper, Transcript, Word, join_pieces


def test_pieces_without_a_leading_space_join_the_previous_word():
    pieces = [Word(" paid", 0.0, 0.4, 0.9), Word(" $47", 0.5, 1.0, 0.8), Word(".2", 1.0, 1.3, 0.6)]
    assert join_pieces(pieces) == (Word("paid", 0.0, 0.4, 0.9), Word("$47.2", 0.5, 1.3, 0.6))


def test_first_piece_may_lack_a_space_and_empty_pieces_are_dropped():
    pieces = [Word("Hello", 0.0, 0.4, 0.9), Word(" ", 0.4, 0.5, 0.1), Word(" you", 0.5, 0.8, 0.9)]
    assert [word.text for word in join_pieces(pieces)] == ["Hello", "you"]


def test_identity_differs_between_models_and_needs_no_model():
    small, tiny = FasterWhisper("small.en").identity, FasterWhisper("tiny.en").identity
    assert small != tiny
    assert {"backend", "faster-whisper", "ctranslate2", "model", "beam_size"} <= small.keys()


@pytest.mark.slow
def test_real_model_accepts_any_sample_rate():
    samples = np.random.default_rng(0).uniform(-0.01, 0.01, 2 * 44100).astype(np.float32)
    assert isinstance(FasterWhisper("tiny.en").transcribe(samples, 44100), Transcript)


def test_unknown_model_name_is_an_input_problem():
    with pytest.raises(InputError, match="no-such-model"):
        FasterWhisper("no-such-model").transcribe(np.zeros(16000, dtype=np.float32), 16000)


def test_identity_changes_with_the_content_of_a_local_model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.bin").write_bytes(b"first")
    first = FasterWhisper(str(model)).identity
    assert FasterWhisper(str(model)).identity == first
    (model / "model.bin").write_bytes(b"second version")
    assert FasterWhisper(str(model)).identity != first
