"""AstraF0 0.1.0 streaming frontend. Model, provenance and license in assets/pitch/astraf0."""
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent / "assets" / "pitch" / "astraf0" / "astraf0.onnx"
SHA256 = "e1e53f92a9b8c1e541920e83e57865142c74a624d1efd2cc31bc7221837e26f3"
# torch.hann_window(1024, periodic=True).
_WINDOW = np.hanning(1025)[:-1].astype(np.float32)
_THRESHOLD = .06


def magnitude(audio):
    """16 kHz mono [1, samples] -> centered magnitude [1, samples//160+1, 513]."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 1 or x.shape[1] <= 512:
        raise ValueError("Expected mono 16 kHz audio longer than 512 samples")
    padded = np.pad(x[0], 512, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::160]
    spec = np.fft.rfft(frames * _WINDOW)
    values = np.sqrt(spec.real**2 + spec.imag**2 + 1e-6)
    return np.ascontiguousarray(values[None, :], dtype=np.float32)


def decode(output, frames):
    # Discard the extra frame at the very end, as in the RMVPE path.
    if output.shape != (1, frames + 1, 2):
        raise ValueError("Expected AstraF0 Hz and confidence at a 10 ms hop")
    hz, confidence = output[0, :frames].T
    return np.where(confidence > _THRESHOLD, hz, 0.)
