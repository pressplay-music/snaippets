from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

WriteAudio = Callable[..., Path]


@pytest.fixture
def write_audio() -> WriteAudio:
    """Write quiet generated noise; the same arguments always give the same samples."""

    def write(
        path: Path, seconds: float = 1.0, rate: int = 16000, channels: int = 1, subtype: str | None = None
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        samples = np.random.default_rng(0).uniform(-0.1, 0.1, (int(seconds * rate), channels))
        sf.write(path, samples, rate, subtype=subtype)
        return path

    return write


@pytest.fixture
def bursts(tmp_path: Path) -> Path:
    """Write an MP3 of 20 s whose frames depend strongly on the ones before them: short bursts over a tone."""
    rate = 16000
    seconds = np.arange(20 * rate) / rate
    noise = np.random.default_rng(0).uniform(-0.8, 0.8, seconds.size) * (seconds % 0.5 < 0.05)
    path = tmp_path / "bursts.mp3"
    sf.write(path, noise + 0.1 * np.sin(2 * np.pi * 440 * seconds), rate)
    return path


@pytest.fixture
def decode() -> Callable[[Path], npt.NDArray[np.float32]]:
    """Decode a file with a single read. sf.read would first jump to the start, which changes an MP3."""

    def read(path: Path) -> npt.NDArray[np.float32]:
        with sf.SoundFile(path) as file:
            samples: npt.NDArray[np.float32] = file.read(dtype="float32")
        return samples

    return read
