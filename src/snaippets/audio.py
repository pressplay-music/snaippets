"""Read a recording from start to end, block by block, so that a long one is never completely in memory."""

from typing import Any

import numpy.typing as npt
import soundfile as sf

BLOCK_SECONDS = 60


class SequentialFile(sf.SoundFile):  # type: ignore[misc]
    """A sound file that never jumps to another position.

    An MP3 frame can depend on the frames before it. After a jump they are missing, which causes decoder
    errors and different samples. Unless a file is not seekable, soundfile jumps after every read, even though
    it is already at the right position.
    """

    def seekable(self) -> bool:
        return False

    def read_block(self, dtype: str) -> npt.NDArray[Any]:
        """Return the next block with all channels, which is empty at the end of the file."""
        block: npt.NDArray[Any] = self.read(BLOCK_SECONDS * self.samplerate, dtype=dtype, always_2d=True)
        return block
