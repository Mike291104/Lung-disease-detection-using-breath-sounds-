"""Audio loading, segmentation, MFCC extraction, and feature summaries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union


@dataclass(frozen=True)
class AudioPreprocessConfig:
    target_sample_rate: int = 1000
    segment_duration_seconds: float = 5.0
    n_mfcc: int = 75
    fmin_hz: int = 0
    fmax_hz: int = 500
    n_fft: int = 256
    hop_length: int = 128
    target_frames: int = 75
    min_partial_segment_coverage: float = 0.5


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "numpy is required for audio preprocessing. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc
    return np


def _require_librosa():
    try:
        import librosa
    except ImportError as exc:
        raise ImportError(
            "librosa is required to load audio and compute MFCCs. Install dependencies "
            "with `python3 -m pip install -r requirements.txt`."
        ) from exc
    return librosa


def load_audio_file(path: Union[str, Path], target_sample_rate: int = 1000):
    """Load mono audio with librosa and normalize it to [-1, 1]."""

    librosa = _require_librosa()
    y, sr = librosa.load(str(path), sr=target_sample_rate, mono=True)
    return normalize_audio(y), sr


def normalize_audio(samples: Any):
    np = _require_numpy()
    audio = np.asarray(samples, dtype=np.float32)
    audio = np.nan_to_num(audio, copy=False)
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak
    return audio


def segment_signal(
    samples: Any,
    sample_rate: int,
    segment_duration_seconds: float,
    min_partial_segment_coverage: float = 0.5,
):
    """Split audio into fixed-size segments, padding useful partial segments."""

    np = _require_numpy()
    audio = np.asarray(samples, dtype=np.float32)
    segment_length = int(round(sample_rate * segment_duration_seconds))
    if segment_length <= 0:
        raise ValueError("segment_duration_seconds must produce at least one sample")
    if audio.size == 0:
        return [np.zeros(segment_length, dtype=np.float32)]

    segments = []
    for start in range(0, audio.size, segment_length):
        segment = audio[start : start + segment_length]
        if segment.size == segment_length:
            segments.append(segment)
            continue

        coverage = segment.size / segment_length
        if start == 0 or coverage >= min_partial_segment_coverage:
            padded = np.pad(segment, (0, segment_length - segment.size), mode="constant")
            segments.append(padded.astype(np.float32))

    if not segments:
        segments.append(np.zeros(segment_length, dtype=np.float32))
    return segments


def pad_or_truncate_mfcc(mfcc: Any, n_mfcc: int = 75, target_frames: int = 75):
    """Normalize an MFCC matrix to `(n_mfcc, target_frames)`."""

    np = _require_numpy()
    matrix = np.asarray(mfcc, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("MFCC input must be a 2D matrix")

    rows, cols = matrix.shape
    if rows < n_mfcc:
        matrix = np.pad(matrix, ((0, n_mfcc - rows), (0, 0)), mode="constant")
    elif rows > n_mfcc:
        matrix = matrix[:n_mfcc, :]

    rows, cols = matrix.shape
    if cols < target_frames:
        matrix = np.pad(matrix, ((0, 0), (0, target_frames - cols)), mode="constant")
    elif cols > target_frames:
        matrix = matrix[:, :target_frames]

    return matrix.astype("float32")


def extract_mfcc(segment: Any, sample_rate: int, config: AudioPreprocessConfig):
    librosa = _require_librosa()
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=sample_rate,
        n_mfcc=config.n_mfcc,
        fmin=config.fmin_hz,
        fmax=config.fmax_hz,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
    return pad_or_truncate_mfcc(
        mfcc,
        n_mfcc=config.n_mfcc,
        target_frames=config.target_frames,
    )


def preprocess_audio_file(path: Union[str, Path], config: AudioPreprocessConfig):
    np = _require_numpy()
    waveform, sample_rate = load_audio_file(path, target_sample_rate=config.target_sample_rate)
    segments = segment_signal(
        waveform,
        sample_rate=sample_rate,
        segment_duration_seconds=config.segment_duration_seconds,
        min_partial_segment_coverage=config.min_partial_segment_coverage,
    )
    mfcc_segments = [extract_mfcc(segment, sample_rate, config) for segment in segments]
    return np.stack(mfcc_segments).astype("float32"), waveform, sample_rate


def compute_audio_features(
    waveform: Any,
    sample_rate: int,
    mfcc_segments: Optional[Any] = None,
) -> dict[str, Any]:
    np = _require_numpy()
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.size == 0:
        return {
            "duration_seconds": 0.0,
            "rms_energy": 0.0,
            "peak_amplitude": 0.0,
            "zero_crossing_rate": 0.0,
            "dominant_frequency_hz": 0.0,
            "segment_count": 0,
        }

    duration = audio.size / float(sample_rate)
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    signs = np.signbit(audio)
    zero_crossings = float(np.mean(signs[1:] != signs[:-1])) if audio.size > 1 else 0.0
    dominant_frequency = _dominant_frequency(audio, sample_rate)

    features: dict[str, Any] = {
        "duration_seconds": round(duration, 3),
        "rms_energy": round(rms, 5),
        "peak_amplitude": round(peak, 5),
        "zero_crossing_rate": round(zero_crossings, 5),
        "dominant_frequency_hz": round(dominant_frequency, 2),
    }

    if mfcc_segments is not None:
        mfcc_array = np.asarray(mfcc_segments, dtype=np.float32)
        features["segment_count"] = int(mfcc_array.shape[0])
        features["mfcc_mean"] = round(float(np.mean(mfcc_array)), 5)
        features["mfcc_std"] = round(float(np.std(mfcc_array)), 5)
    else:
        features["segment_count"] = 0

    return features


def _dominant_frequency(audio: Any, sample_rate: int) -> float:
    np = _require_numpy()
    if audio.size < 2:
        return 0.0
    window = np.hanning(audio.size)
    spectrum = np.abs(np.fft.rfft(audio * window))
    if spectrum.size <= 1:
        return 0.0
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / sample_rate)
    idx = int(np.argmax(spectrum[1:]) + 1)
    return float(freqs[idx])


def downsample_preview(values: Sequence[float], max_points: int = 1200) -> list[float]:
    """Return a compact waveform preview for UI rendering."""

    if max_points <= 0:
        return []
    length = len(values)
    if length == 0:
        return []
    if length <= max_points:
        return [float(v) for v in values]

    step = int(math.ceil(length / max_points))
    return [float(values[index]) for index in range(0, length, step)][:max_points]


def matrix_preview(matrix: Any, rows: int = 40, cols: int = 75) -> list[list[float]]:
    np = _require_numpy()
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    arr = arr[:rows, :cols]
    return [[float(value) for value in row] for row in arr]
