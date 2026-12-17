"""ONNX inference for the Microsoft DNS Challenge P.808 and P.835 models."""

from math import gcd
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


DNSMOS_COLUMNS = ("dnsmos_p808", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl")
DNSMOS_RATE = 16_000
WINDOW_SECONDS = 9.01
WINDOW_SAMPLES = round(WINDOW_SECONDS * DNSMOS_RATE)
MEL_FFT_SIZE = 321
MEL_HOP = 160
MEL_BANDS = 120
P808_WINDOWS_PER_BATCH = 8
# Calibration for the non-personalized P.835 model, in SIG, BAK, OVRL order.
CALIBRATION = (
    (-0.08397278, 1.22083953, 0.0052439),
    (-0.13166888, 1.60915514, -0.39604546),
    (-0.06766283, 1.11546468, 0.04602535),
)


def mel_filters():
    """Build the area-normalized Slaney filters used by the P.808 model."""
    from scipy.fft import rfftfreq

    linear_spacing = 200 / 3
    log_step = np.log(6.4) / 27
    max_mel = 15 + np.log((DNSMOS_RATE / 2) / 1000) / log_step
    mel = np.linspace(0, max_mel, MEL_BANDS + 2)
    hz = np.where(mel < 15, linear_spacing * mel, 1000 * np.exp(log_step * (mel - 15)))
    widths = np.diff(hz)
    offsets = hz[:, None] - rfftfreq(MEL_FFT_SIZE, 1 / DNSMOS_RATE)
    rising = -offsets[:-2] / widths[:-1, None]
    falling = offsets[2:] / widths[1:, None]
    filters = np.maximum(0, np.minimum(rising, falling))
    return (filters * (2 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32)


class DNSMOS:
    def __init__(self, p835_threads=1, device="cpu"):
        import onnxruntime as ort
        from scipy.signal.windows import hann
        from scipy.sparse import csr_matrix

        models = Path(__file__).resolve().parents[1] / "models"
        p808_path = models / "model_v8.onnx"
        p835_path = models / "sig_bak_ovr.onnx"
        for path in (p808_path, p835_path):
            if not path.is_file():
                raise FileNotFoundError(f"DNSMOS model file is missing: {path}")

        providers = ["CPUExecutionProvider"]
        cuda_provider = "CUDAExecutionProvider"
        if device == "cuda":
            if cuda_provider not in ort.get_available_providers():
                raise RuntimeError("CUDA DNSMOS requires onnxruntime-gpu with CUDAExecutionProvider")
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls(msvc=False)
            providers.insert(0, (cuda_provider, {"use_tf32": "0"}))

        def load_session(path, threads):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            if device == "cuda":
                if cuda_provider not in session.get_providers():
                    raise RuntimeError(
                        "Could not start CUDA DNSMOS. Check the NVIDIA driver and CUDA/cuDNN libraries"
                    )
                session.disable_fallback()
            return session

        self.p808 = load_session(p808_path, 1)
        self.p835 = load_session(p835_path, p835_threads)
        self.filters = csr_matrix(mel_filters())
        self.window = hann(MEL_FFT_SIZE, sym=False).astype(np.float32)

    def _mel_power(self, frames):
        from scipy.fft import rfft

        power = np.abs(rfft(frames * self.window, axis=-1)) ** 2
        return (self.filters @ power.T).T

    @staticmethod
    def _scale_features(mel_power):
        db = 10 * np.log10(np.maximum(mel_power, 1e-10))
        db -= db.max()
        return ((np.maximum(db, -80) + 40) / 40)[None, :, :]

    def p808_features(self, audio):
        padded = np.pad(audio, MEL_FFT_SIZE // 2)
        frames = sliding_window_view(padded, MEL_FFT_SIZE)[::MEL_HOP]
        return self._scale_features(self._mel_power(frames))

    def _p808_feature_windows(self, audio, hops, window_samples):
        length = window_samples - MEL_HOP
        half_fft = MEL_FFT_SIZE // 2
        frames_per_window = length // MEL_HOP
        frames_per_hop = DNSMOS_RATE // MEL_HOP
        for first_hop in range(0, hops, P808_WINDOWS_PER_BATCH):
            count = min(P808_WINDOWS_PER_BATCH, hops - first_hop)
            start = first_hop * DNSMOS_RATE
            samples = audio[start : start + (count - 1) * DNSMOS_RATE + length]
            if count == 1:
                yield self.p808_features(samples)
                continue

            frames = sliding_window_view(np.pad(samples, half_fft), MEL_FFT_SIZE)[::MEL_HOP]
            mel_power = self._mel_power(frames)
            windows = sliding_window_view(samples, length)[::DNSMOS_RATE]
            # Recompute the edge frames with the zero padding for each window.
            first_frames = np.pad(windows[:, : half_fft + 1], ((0, 0), (half_fft, 0)))
            last_frames = np.pad(windows[:, -2 * half_fft :], ((0, 0), (0, 1)))
            first_power = self._mel_power(first_frames)
            last_power = self._mel_power(last_frames)
            for index in range(count):
                offset = index * frames_per_hop
                window_power = mel_power[offset : offset + frames_per_window].copy()
                window_power[0] = first_power[index]
                window_power[-1] = last_power[index]
                yield self._scale_features(window_power)

    def _score_window(self, audio, features):
        try:
            p808 = self.p808.run(None, {"input_1": features})[0][0, 0]
            p835 = self.p835.run(None, {"input_1": audio[None, :]})[0][0]
        except Exception as error:
            raise RuntimeError(f"ONNX model inference failed: {error}") from error
        calibrated = [
            np.polyval(coefficients, float(score)) for coefficients, score in zip(CALIBRATION, p835)
        ]
        return [p808, *calibrated]

    def __call__(self, audio, rate=DNSMOS_RATE):
        if not len(audio):
            raise ValueError("DNSMOS requires a non-empty signal")
        audio = audio.astype(np.float32)
        if rate != DNSMOS_RATE:
            from soxr import resample

            # Match librosa's default quality and output length in the reference implementation.
            length = int(np.ceil(len(audio) * (DNSMOS_RATE / rate)))
            audio = resample(audio, rate, DNSMOS_RATE, quality="HQ")[:length]
            if len(audio) < length:
                audio = np.pad(audio, (0, length - len(audio)))
        source_samples = len(audio)
        if source_samples < WINDOW_SAMPLES:
            repeats = (WINDOW_SAMPLES + source_samples - 1) // source_samples
            # The reference doubles the signal until it holds a full window.
            audio = np.tile(audio, 1 << (repeats - 1).bit_length())

        # Match the DNS Challenge window count and one-second hop.
        hops = int(len(audio) // DNSMOS_RATE - WINDOW_SECONDS) + 1
        # Hops that start at the same offset in the repeated audio are identical.
        distinct_hops = min(hops, source_samples // gcd(source_samples, DNSMOS_RATE))

        scores = []
        feature_windows = self._p808_feature_windows(audio, distinct_hops, WINDOW_SAMPLES)
        for hop, features in enumerate(feature_windows):
            start = hop * DNSMOS_RATE
            segment = audio[start : start + WINDOW_SAMPLES]
            scores.append(self._score_window(segment, features))
        if distinct_hops < hops:
            scores = [scores[hop % distinct_hops] for hop in range(hops)]
        return dict(zip(DNSMOS_COLUMNS, np.mean(scores, axis=0)))
