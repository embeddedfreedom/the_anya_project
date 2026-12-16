"""Framework-wide defaults.

Domain-specific weights, thresholds, and mode graphs live in each domain's
``config.py``.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    trace_format: str = "text"
    abandonment_threshold: float = 0.8
    projection_horizon: int = 2
    beam_width: int = 4


DEFAULT_SETTINGS = Settings()
