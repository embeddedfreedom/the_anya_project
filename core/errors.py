"""Error hierarchy (Section 9.9)."""


class AnyaError(Exception):
    """Base class for all ANYA errors."""


class PerceptionError(AnyaError):
    """Frame marked degraded; three consecutive failures trigger fail-safe."""


class ConceptError(AnyaError):
    """Reject a teacher edit or autonomous promotion; keep previous version."""


class PersistenceError(AnyaError):
    """Quarantine unreadable data; enter safe mode if critical."""


class ProjectionError(AnyaError):
    """Reject the candidate and record exception type and step."""


class PluginError(AnyaError):
    """Disable the plugin for the session."""


class FailSafeRequired(AnyaError):
    """Invoke the domain fail-safe hook."""
