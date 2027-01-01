from collections.abc import Callable
from pathlib import Path

import numpy as np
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
