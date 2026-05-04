"""Spectrogram features matching the STM32 FFT pipeline.

This is the single source of truth for the FFT recipe shared between training
(``train_bearing_crnn.py``) and on-device inference. Each STM32 FFT frame is
built in firmware (``Core/Src/fft_processor.c``) by:

  1. Removing the DC mean from ``FFT_SIZE`` input samples.
  2. Multiplying by a periodic Hann window ``w[n] = 0.5 * (1 - cos(2*pi*n/N))``.
  3. Running a real FFT to get ``FFT_SIZE/2 + 1`` bins.
  4. Reporting magnitudes: ``|X[0]|`` (DC), ``|X[N/2]|`` (Nyquist), and
     ``sqrt(Re^2 + Im^2)`` for intermediate bins.

``stm32_magnitude_frame`` reproduces those four steps on numpy arrays so the
training set spectrograms are bit-comparable to what the Pi receives over UART.
The post-FFT pipeline (dB conversion + per-spectrogram z-score) is applied
identically at training and inference time via ``prepare_model_input``.

Keep the post-FFT helpers (``magnitudes_to_log_db``, ``normalize_spectrogram``,
``prepare_model_input``) in lock-step with
``RPi5/Inference/spectrogram_features.py`` — Training and RPi5 are independent
``uv`` projects so the file is intentionally duplicated.
"""

from __future__ import annotations

import numpy as np

STM32_FFT_SIZE = 1024
STM32_BINS = STM32_FFT_SIZE // 2 + 1
STM32_SAMPLE_RATE_HZ = 26666.7
DATASET_SAMPLE_RATE_HZ = 25600.0
DEFAULT_TIME_FRAMES = 30
LOG_EPS = 1e-10
MODEL_AXES = ("X", "Y")


def make_periodic_hann(n: int) -> np.ndarray:
    """Return the periodic Hann window the STM32 firmware uses (length n)."""
    if n <= 0:
        raise ValueError("n must be positive")
    indices = np.arange(n, dtype=np.float32)
    return (0.5 * (1.0 - np.cos(2.0 * np.pi * indices / n))).astype(np.float32)


def stm32_magnitude_frame(samples: np.ndarray, hann: np.ndarray) -> np.ndarray:
    """Compute the single-sided magnitude spectrum of one FFT frame.

    Reproduces ``fft_processor_run``: DC-remove, Hann-window, RFFT, |X[k]|.
    ``samples`` and ``hann`` must have the same final dimension. The output
    has shape ``samples.shape[:-1] + (n//2 + 1,)``.
    """
    samples = np.asarray(samples, dtype=np.float32)
    hann = np.asarray(hann, dtype=np.float32)
    if samples.shape[-1] != hann.shape[-1]:
        raise ValueError(
            f"samples last-dim ({samples.shape[-1]}) must match hann length "
            f"({hann.shape[-1]})"
        )
    centered = samples - samples.mean(axis=-1, keepdims=True)
    windowed = centered * hann
    spectrum = np.fft.rfft(windowed, axis=-1)
    return np.abs(spectrum).astype(np.float32)


def build_axis_spectrogram(
    samples_1d: np.ndarray,
    *,
    fft_size: int = STM32_FFT_SIZE,
    time_frames: int = DEFAULT_TIME_FRAMES,
    hop: int | None = None,
    hann: np.ndarray | None = None,
) -> np.ndarray:
    """Slice ``samples_1d`` into ``time_frames`` frames and stack their magnitudes.

    Returns an array of shape ``(time_frames, fft_size // 2 + 1)``. ``hop``
    defaults to ``fft_size`` (no overlap), which mirrors the STM32 capture
    cadence: each FFT frame consumes a fresh ``FFT_SIZE``-sample window.
    """
    samples_1d = np.asarray(samples_1d, dtype=np.float32).ravel()
    if hop is None:
        hop = fft_size
    if hop <= 0:
        raise ValueError("hop must be positive")
    needed = (time_frames - 1) * hop + fft_size
    if samples_1d.shape[0] < needed:
        raise ValueError(
            f"need at least {needed} samples for time_frames={time_frames} "
            f"hop={hop} fft_size={fft_size}, got {samples_1d.shape[0]}"
        )
    if hann is None:
        hann = make_periodic_hann(fft_size)
    frames = np.empty((time_frames, fft_size // 2 + 1), dtype=np.float32)
    for t in range(time_frames):
        start = t * hop
        frames[t] = stm32_magnitude_frame(samples_1d[start : start + fft_size], hann)
    return frames


def magnitudes_to_log_db(magnitudes: np.ndarray, eps: float = LOG_EPS) -> np.ndarray:
    """Convert linear magnitudes to dB-style log magnitudes."""
    floor = np.maximum(np.asarray(magnitudes, dtype=np.float32), eps)
    return (20.0 * np.log10(floor)).astype(np.float32)


def normalize_spectrogram(log_spectrogram: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-std per spectrogram (last two dims treated as image)."""
    arr = np.asarray(log_spectrogram, dtype=np.float32)
    mean = arr.mean()
    std = arr.std()
    if std < 1e-6:
        return arr - mean
    return ((arr - mean) / std).astype(np.float32)


def prepare_model_input(magnitudes_per_axis: np.ndarray) -> np.ndarray:
    """Apply dB + per-spectrogram z-score to ``(axes, time_frames, bins)`` magnitudes.

    Used by both the training Dataset (after building per-axis spectrograms
    from raw CSV samples) and the Pi inference path (after collecting
    streamed FFT frames). Output shape matches the input.
    """
    arr = np.asarray(magnitudes_per_axis, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(
            f"magnitudes_per_axis must have shape (axes, time_frames, bins); "
            f"got {arr.shape}"
        )
    log_db = magnitudes_to_log_db(arr)
    return normalize_spectrogram(log_db)


def apply_specaugment(
    spectrogram: np.ndarray,
    *,
    time_masks: int = 2,
    time_width: int = 4,
    freq_masks: int = 2,
    freq_width: int = 24,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Random time + frequency masking on a normalized spectrogram.

    The input is expected post-z-score so masked-out regions (set to 0) sit at
    the spectrogram mean and act as the standard "missing-information"
    regularizer described in the SpecAugment paper. Operates in place on a
    copy and returns the augmented array.
    """
    arr = np.asarray(spectrogram, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(
            f"spectrogram must have shape (axes, time_frames, bins); got {arr.shape}"
        )
    rng = rng if rng is not None else np.random.default_rng()
    out = arr.copy()
    _, time_frames, bins = out.shape
    for _ in range(time_masks):
        width = int(rng.integers(0, time_width + 1))
        if width <= 0 or width >= time_frames:
            continue
        start = int(rng.integers(0, time_frames - width + 1))
        out[:, start : start + width, :] = 0.0
    for _ in range(freq_masks):
        width = int(rng.integers(0, freq_width + 1))
        if width <= 0 or width >= bins:
            continue
        start = int(rng.integers(0, bins - width + 1))
        out[:, :, start : start + width] = 0.0
    return out


def maybe_swap_channels(
    spectrogram: np.ndarray,
    *,
    probability: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Swap the first two channels with the given probability.

    Forces the model to be channel-symmetric on its (X, Y) input pair: the
    sensor's "horizontal" / "vertical" labels carry no inherent semantic
    meaning for damage detection, so randomizing the order at training time
    discourages the model from memorising channel-specific features.
    """
    arr = np.asarray(spectrogram, dtype=np.float32)
    if arr.shape[0] < 2:
        return arr
    rng = rng if rng is not None else np.random.default_rng()
    if rng.random() < probability:
        return arr[[1, 0] + list(range(2, arr.shape[0]))].copy()
    return arr
