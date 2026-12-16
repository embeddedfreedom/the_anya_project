"""AV agent policy features (Section 8.5).

Domain-defined features the AgentModel keys on: relative lane, relative
speed, relative distance, ego last action. No learning — hand-crafted
classical features.
"""

QUANTIZATION_BINS = 8


def quantize_feature(value: float, min_val: float, max_val: float) -> int:
    """Quantize a continuous feature to a discrete bin."""
    if max_val <= min_val:
        return 0
    normalized = (value - min_val) / (max_val - min_val)
    return max(0, min(QUANTIZATION_BINS - 1, int(normalized * QUANTIZATION_BINS)))
