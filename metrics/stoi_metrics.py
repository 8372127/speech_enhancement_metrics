"""STOI and extended STOI scoring."""

from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from pystoi.stoi import BETA, DYN_RANGE, FS, N, NFFT, N_FRAME, OBM
from pystoi.utils import EPS, _resample_window_oct
from scipy.signal import resample_poly


def check_reference(reference, rate):
    if not np.any(reference) or len(reference) * FS <= N_FRAME * rate:
        raise ValueError("STOI and ESTOI require a reference with enough speech frames")


def stoi_score(reference, enhanced, rate, extended):
    """Score one selected STOI variant on the CPU."""
    metric = "estoi" if extended else "stoi"
    return stoi_scores(reference, enhanced, rate, (metric,))[metric]


@lru_cache(maxsize=16)
def _resampling_filter(rate):
    # Match pystoi's Octave-compatible filter, including its gain normalization.
    window = _resample_window_oct(FS, rate)
    return window / np.sum(window)


def _overlap_add(frames, hop):
    # STOI uses half-window hops, so each output block has at most two contributors.
    halves = frames.reshape(-1, 2, hop)
    joined = np.empty((len(halves) + 1, hop), dtype=frames.dtype)
    joined[:-1] = halves[:, 0]
    joined[-1] = 0
    joined[1:] += halves[:, 1]
    return joined.ravel()


def _remove_silent_frames(reference, enhanced, window, hop):
    # Match the reference frame starts and keep/drop decision based on clean speech.
    reference_frames = sliding_window_view(reference, N_FRAME)[:-1:hop] * window
    energies = 20 * np.log10(np.linalg.norm(reference_frames, axis=1) + EPS)
    active = np.max(energies) - DYN_RANGE - energies < 0
    enhanced_frames = sliding_window_view(enhanced, N_FRAME)[:-1:hop][active] * window
    return _overlap_add(reference_frames[active], hop), _overlap_add(enhanced_frames, hop)


def octave_segments(audio, window, bands, array_module):
    # The reference STFT uses frame starts strictly before len(audio) - N_FRAME.
    windows = array_module.lib.stride_tricks.sliding_window_view
    frames = windows(array_module.asarray(audio), N_FRAME)[:-1 : N_FRAME // 2]
    spectrum = array_module.fft.rfft(frames * window, n=NFFT, axis=-1)
    power = array_module.abs(spectrum) ** 2
    energies = array_module.sqrt(power @ bands.T)
    return windows(energies.T, N, axis=-1).transpose(1, 0, 2)


def normalize_estoi(segments, array_module):
    # Use the same perturbations and operation order as pystoi for zero-norm vectors.
    normalized = segments + array_module.asarray(EPS * np.random.standard_normal(segments.shape))
    normalized -= normalized.mean(axis=2, keepdims=True)
    normalized /= array_module.linalg.norm(normalized, axis=2, keepdims=True)
    normalized += array_module.asarray(EPS * np.random.standard_normal(segments.shape))
    normalized -= normalized.mean(axis=1, keepdims=True)
    normalized /= array_module.linalg.norm(normalized, axis=1, keepdims=True)
    return normalized


def _stoi_correlation(ref_segments, enh_segments, array_module):
    norm = array_module.linalg.norm
    scale = norm(ref_segments, axis=2, keepdims=True) / (norm(enh_segments, axis=2, keepdims=True) + EPS)
    clipped = array_module.minimum(enh_segments * scale, ref_segments * (1 + 10 ** (-BETA / 20)))
    clipped -= clipped.mean(axis=2, keepdims=True)
    centered = ref_segments - ref_segments.mean(axis=2, keepdims=True)
    clipped /= norm(clipped, axis=2, keepdims=True) + EPS
    centered /= norm(centered, axis=2, keepdims=True) + EPS
    return float(array_module.sum(clipped * centered, axis=2).mean())


def stoi_scores(reference, enhanced, rate, metrics, array_module=np):
    """Score selected STOI variants using a shared octave-band spectrum."""
    check_reference(reference, rate)
    if rate != FS:
        window = _resampling_filter(rate)
        reference = resample_poly(reference, FS, rate, window=window)
        enhanced = resample_poly(enhanced, FS, rate, window=window)
    analysis_window = np.hanning(N_FRAME + 2)[1:-1]
    hop = N_FRAME // 2
    reference, enhanced = _remove_silent_frames(reference, enhanced, analysis_window, hop)
    if len(reference) <= N_FRAME + (N - 1) * hop:
        raise ValueError("Not enough STFT frames after removing silent frames")

    window = array_module.asarray(analysis_window)
    bands = array_module.asarray(OBM)
    ref_segments = octave_segments(reference, window, bands, array_module)
    enh_segments = octave_segments(enhanced, window, bands, array_module)

    scores = {}
    if "stoi" in metrics:
        scores["stoi"] = _stoi_correlation(ref_segments, enh_segments, array_module)
    if "estoi" in metrics:
        ref_normalized = normalize_estoi(ref_segments, array_module)
        enh_normalized = normalize_estoi(enh_segments, array_module)
        total = array_module.sum(ref_normalized * enh_normalized)
        scores["estoi"] = float(total / (N * ref_segments.shape[0]))
    return scores


def stoi_cuda_scores(reference, enhanced, rate, metrics, cuda):
    """Score STOI/ESTOI using the provided CUDA array module."""
    return stoi_scores(reference, enhanced, rate, metrics, cuda)
