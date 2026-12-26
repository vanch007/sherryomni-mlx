"""Pure MLX/NumPy audio frontend & I/O for SherryOmni 1.0 (CohereAsrV2 log-mel)."""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
OUT_SAMPLE_RATE = 24000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128
PREEMPH = 0.97
DITHER = 1e-5
LOG_GUARD = float(2**-24)
NORM_EPS = 1e-5


def _hertz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    freq_arr = np.asarray(freq, dtype=np.float64)
    mels = (freq_arr - f_min) / f_sp
    mask = freq_arr >= min_log_hz
    mels = np.where(mask, min_log_mel + np.log(np.maximum(freq_arr, 1e-30) / min_log_hz) / logstep, mels)
    return float(mels) if np.ndim(freq) == 0 else mels


def _mel_to_hertz_slaney(mels: np.ndarray | float) -> np.ndarray | float:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    mel_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_min + f_sp * mel_arr
    mask = mel_arr >= min_log_mel
    freqs = np.where(mask, min_log_hz * np.exp(logstep * (mel_arr - min_log_mel)), freqs)
    return float(freqs) if np.ndim(mels) == 0 else freqs


@lru_cache(maxsize=1)
def _slaney_mel_filters() -> np.ndarray:
    """Exact match to vLLM-Omni SherryOmni `_mel_filters()` (FP32 Slaney normalized [128, 257])."""
    num_freq_bins = N_FFT // 2 + 1  # 257
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, num_freq_bins, dtype=np.float64)
    mel_min = _hertz_to_mel_slaney(0.0)
    mel_max = _hertz_to_mel_slaney(8000.0)
    mel_points = np.linspace(mel_min, mel_max, N_MELS + 2, dtype=np.float64)
    hz_points = _mel_to_hertz_slaney(mel_points)

    # Triangular filters matching transformers.audio_utils.mel_filter_bank(..., mel_scale="slaney")
    fdiff = np.diff(hz_points)
    slopes = np.expand_dims(hz_points, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / fdiff[:-1]
    up_slopes = slopes[:, 2:] / fdiff[1:]
    bank = np.maximum(0.0, np.minimum(down_slopes, up_slopes)).astype(np.float32)

    edges = hz_points.astype(np.float32)
    enorm = (2.0 / (edges[2:] - edges[:-2])).astype(np.float32)
    bank = bank * enorm[None, :]
    return np.ascontiguousarray(bank.T, dtype=np.float32)  # [128, 257]


@lru_cache(maxsize=1)
def _padded_hann_window() -> np.ndarray:
    """Periodic=False Hann(400) centered inside N_FFT=512 (matching torch.stft)."""
    win = np.hanning(WIN_LENGTH).astype(np.float32)
    pad_total = N_FFT - WIN_LENGTH
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return np.pad(win, (pad_left, pad_right), mode="constant").astype(np.float32)


def _deterministic_dither(length: int) -> np.ndarray:
    """Seeded Gaussian dither (note: deterministic per clip length for batch invariance)."""
    rng = np.random.default_rng(length)
    return rng.standard_normal(length, dtype=np.float32)


def extract_audio_features(
    waves: list[np.ndarray] | np.ndarray,
    sampling_rate: int = SAMPLE_RATE,
    *,
    apply_dither: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Extract CohereAsrV2 log-mel features matching vLLM-Omni `extract_audio`.

    Returns:
        audio_features: [B, T_max, 128] float32
        audio_mask: [B, T_max] bool
        audio_lengths: [B] int32 (paired FastConformer output lengths = (T + 15) // 16)
    """
    if isinstance(waves, np.ndarray) and waves.ndim == 1:
        wave_list = [waves]
    else:
        wave_list = list(waves)

    if not wave_list or sampling_rate != SAMPLE_RATE:
        raise ValueError(f"Expected non-empty mono audio at {SAMPLE_RATE} Hz, got sr={sampling_rate}")

    for w in wave_list:
        if np.ndim(w) != 1 or not 320 <= len(w) <= 480000 or not np.isfinite(w).all():
            raise ValueError(
                f"Expected finite mono audio of 20 ms to 30 s ({320}..{480000} samples) at 16 kHz, got shape {np.shape(w)}"
            )

    fb = _slaney_mel_filters()
    win = _padded_hann_window()
    mels: list[np.ndarray] = []
    valid_lens: list[int] = []

    for w in wave_list:
        x = np.asarray(w, dtype=np.float32)
        if apply_dither:
            x = x + DITHER * _deterministic_dither(len(x))
        x_pre = np.empty_like(x)
        x_pre[0] = x[0]
        x_pre[1:] = x[1:] - PREEMPH * x[:-1]

        # Center=True, pad_mode='constant' with N_FFT//2 on both sides (matches torch.stft).
        pad = N_FFT // 2
        x_pad = np.pad(x_pre, (pad, pad), mode="constant")
        n_frames = 1 + (len(x_pad) - N_FFT) // HOP_LENGTH
        idx = np.arange(N_FFT)[None, :] + (np.arange(n_frames) * HOP_LENGTH)[:, None]
        frames = x_pad[idx] * win[None, :]
        spec = np.fft.rfft(frames, n=N_FFT, axis=-1)  # [n_frames, 257]
        power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)
        mel = np.log(power @ fb.T + LOG_GUARD)  # [n_frames, 128]
        length = len(w) // HOP_LENGTH
        length = min(length, n_frames)
        valid = mel[:length]
        mean = valid.mean(axis=0, keepdims=True)
        var = ((valid - mean) ** 2).sum(axis=0, keepdims=True) / max(length - 1, 1)
        mel_norm = (mel - mean) / (np.sqrt(var) + NORM_EPS)
        if length < n_frames:
            mel_norm[length:] = 0.0
        mels.append(mel_norm.astype(np.float32))
        valid_lens.append(length)

    max_t = max(m.shape[0] for m in mels)
    batch = len(mels)
    feats = np.zeros((batch, max_t, N_MELS), dtype=np.float32)
    mask = np.zeros((batch, max_t), dtype=np.bool_)
    for i, (m, vl) in enumerate(zip(mels, valid_lens)):
        feats[i, : m.shape[0]] = m
        mask[i, :vl] = True
    audio_lengths = (mask.sum(axis=-1) + 15) // 16
    return (
        mx.array(feats, dtype=mx.float32),
        mx.array(mask, dtype=mx.bool_),
        mx.array(audio_lengths, dtype=mx.int32),
    )


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load mono float32 audio resampled to `target_sr` (16 kHz default)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    try:
        wav, sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != target_sr:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(sr, target_sr)
            mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise
        cmd = [
            ffmpeg,
            "-nostdin",
            "-threads",
            "0",
            "-i",
            str(p),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True)
        return np.frombuffer(res.stdout, dtype=np.float32).copy()


def save_wav(path: str | Path, wav: np.ndarray | mx.array, sample_rate: int = OUT_SAMPLE_RATE) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(out), arr, sample_rate, subtype="PCM_16")
    return out
