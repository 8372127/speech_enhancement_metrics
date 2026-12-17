"""Wideband and narrowband PESQ scoring."""

from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np


PESQ_RATES = {"wb": 16_000, "nb": 8_000}
MIN_PARALLEL_SEGMENTS = 5


def _segment_tasks(reference, enhanced, rate, mode):
    # PESQ is designed for speech clips, and the native implementation can abort on long recordings.
    max_samples = 12 * rate
    segments = (len(reference) + max_samples - 1) // max_samples
    reference_segments = np.array_split(reference, segments)
    enhanced_segments = np.array_split(enhanced, segments)
    return [
        (clean, estimate, rate, mode)
        for clean, estimate in zip(reference_segments, enhanced_segments)
        if np.any(clean)
    ]


def _score_segment(task):
    from pesq import NoUtterancesError, pesq

    clean, estimate, rate, mode = task
    try:
        score = pesq(rate, clean, estimate, mode)
    except NoUtterancesError:
        return 0.0, 0
    return len(clean) * score, len(clean)


def _weighted_score(contributions):
    total = 0.0
    scored_samples = 0
    for weighted_score, samples in contributions:
        total += weighted_score
        scored_samples += samples
    if not scored_samples:
        raise ValueError("PESQ found no scorable speech in the reference")
    return total / scored_samples


def pesq_score(reference, enhanced, rate, mode):
    """Score aligned mono signals at the sampling rate for the PESQ mode."""
    return _weighted_score(map(_score_segment, _segment_tasks(reference, enhanced, rate, mode)))


def _collect_scores(contributions):
    scores = {}
    errors = []
    for metric, segments in contributions.items():
        try:
            scores[metric] = _weighted_score(segments)
        except (ValueError, RuntimeError, RuntimeWarning, MemoryError) as error:
            errors.append(f"{metric}: {error}")
    return scores, errors


def pesq_scores(recordings, jobs):
    """Score the requested PESQ modes for one recording, sharing a worker pool."""
    tasks = {metric: _segment_tasks(*recording) for metric, recording in recordings.items()}
    if jobs <= 1 or max(map(len, tasks.values()), default=0) < MIN_PARALLEL_SEGMENTS:
        contributions = {metric: map(_score_segment, segments) for metric, segments in tasks.items()}
        return _collect_scores(contributions)

    jobs = min(jobs, sum(map(len, tasks.values())))
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        pending = {
            metric: [pool.submit(_score_segment, segment) for segment in segments]
            for metric, segments in tasks.items()
        }
        contributions = {metric: map(Future.result, futures) for metric, futures in pending.items()}
        return _collect_scores(contributions)
