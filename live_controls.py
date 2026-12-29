"""The UI and worker exchange one numeric snapshot per audio block."""
from typing import NamedTuple


CONTENT_PROFILES = ("original", "balanced", "fast", "quality")


class Controls(NamedTuple):
    pitch: float = 0
    formant: float = 0
    output_db: float = 0
    input_db: float = 0
    gate_db: float = -90
    strength: float = 75
    monitor_db: float = -12
    expand: float = 1
    low_hz: float = 120
    low_ratio: float = 1
    high_hz: float = 260
    high_ratio: float = 1
    keep: float = 1
    # Append new fields after content_index for compatibility with older arrays.
    content_index: float = 0
    uv: float = 0
    ending: float = 0
    micro: float = 0

    @property
    def content_profile(self):
        return CONTENT_PROFILES[int(self.content_index)] if self.content_index in range(len(CONTENT_PROFILES)) else "original"

    def pitch_settings(self):
        return dict(intonation_ratio=self.expand, low_pitch_knee=self.low_hz,
                    low_pitch_ratio=self.low_ratio, high_pitch_knee=self.high_hz,
                    high_pitch_ratio=self.high_ratio, unvoiced_keep=bool(self.keep),
                    uv=self.uv, ending=self.ending, micro=self.micro)
