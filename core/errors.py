"""Error hierarchy (Section 9.9)."""


class AnyaError(Exception):
    """Base class for all ANYA errors."""


class PerceptionError(AnyaError):
    """Frame marked degraded; three consecutive failures trigger fail-safe."""


class ConceptError(AnyaError):
    """Reject a teacher edit or autonomous promotion; keep previous version."""


class PersistenceError(AnyaError):
    """Quarantine unreadable data; enter safe mode if critical."""

    def __init__(
        self,
        message: str,
        critical: bool = False,
        path: str | None = None,
        line: int | None = None,
        record_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.critical = bool(critical)
        self.path = path
        self.line = line
        self.record_type = record_type


class ProjectionError(AnyaError):
    """Reject the candidate and record exception type and step."""

    def __init__(
        self,
        message: str,
        step: int | None = None,
        exception_type: str | None = None,
        action_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.step = step
        self.exception_type = exception_type
        self.action_id = action_id


class PluginError(AnyaError):
    """Disable the plugin for the session."""


class FailSafeRequired(AnyaError):
    """Invoke the domain fail-safe hook."""
