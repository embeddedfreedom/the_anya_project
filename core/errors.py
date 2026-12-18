# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Error hierarchy (Section 9.9)."""

# Universal hardening bounds.
MAX_ERROR_MESSAGE_LENGTH = 4096
MAX_ERROR_PATH_LENGTH = 4096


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
        self.message = str(message)[:MAX_ERROR_MESSAGE_LENGTH]
        self.critical = bool(critical)
        self.path = str(path)[:MAX_ERROR_PATH_LENGTH] if path else None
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
        self.message = str(message)[:MAX_ERROR_MESSAGE_LENGTH]
        self.step = step
        self.exception_type = str(exception_type)[:256] if exception_type else None
        self.action_id = str(action_id)[:256] if action_id else None


class PluginError(AnyaError):
    """Disable the plugin for the session."""


class FailSafeRequired(AnyaError):
    """Invoke the domain fail-safe hook."""
