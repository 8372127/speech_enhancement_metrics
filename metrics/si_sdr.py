"""Scale-invariant signal-to-distortion ratio in decibels."""

import numpy as np


def si_sdr(reference, enhanced, array_module=np):
    """Calculate zero-mean SI-SDR from aligned mono signals."""
    reference = array_module.asarray(reference)
    enhanced = array_module.asarray(enhanced)
    reference = reference - reference.mean()
    enhanced = enhanced - enhanced.mean()
    reference_energy = array_module.dot(reference, reference)
    # Mean subtraction can leave a small constant offset due to rounding.
    if (
        reference_energy == 0
        or array_module.dot(enhanced, enhanced) == 0
        or array_module.ptp(reference) == 0
        or array_module.ptp(enhanced) == 0
    ):
        raise ValueError("SI-SDR is undefined for a constant signal")
    target = (array_module.dot(enhanced, reference) / reference_energy) * reference
    residual = enhanced - target
    target_energy = array_module.dot(target, target)
    residual_energy = array_module.dot(residual, residual)
    if residual_energy == 0:
        return np.inf
    if target_energy == 0:
        return -np.inf
    return float(10 * (array_module.log10(target_energy) - array_module.log10(residual_energy)))
