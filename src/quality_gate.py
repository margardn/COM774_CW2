import math


def passes_quality_gate(candidate_mae, reference_mae):
    if not math.isfinite(candidate_mae):
        return False

    if not math.isfinite(reference_mae):
        return False

    if candidate_mae < 0 or reference_mae <= 0:
        return False

    return candidate_mae <= reference_mae
