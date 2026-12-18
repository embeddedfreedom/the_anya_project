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
"""Block 1: reader plugin contract and plugin lifecycle (Sections 5.1, 9.9)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from core.errors import FailSafeRequired, PerceptionError, PluginError
from core.object import Object

# Universal hardening bounds.
MAX_FAILURE_LOG = 10000
MAX_PLUGINS = 256


@dataclass
class PerceptionResult:
    frame_id: str
    timestamp: float
    objects: list[Object]
    degraded: bool = False
    errors: list[str] = field(default_factory=list)


class PerceptionPlugin(ABC):
    name: str
    version: str
    modalities: list[str]
    supported_domains: list[str]

    @abstractmethod
    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        """Convert raw input into new objects without mutating world or book."""


class ReaderRegistry:
    """Validates and tracks reader plugins, counting consecutive failures.

    Three consecutive degraded/failed frames raise ``FailSafeRequired``
    (Section 9.9).  A plugin failure disables that plugin for the session.
    """

    REQUIRED_ATTRIBUTES = ("name", "version", "modalities", "supported_domains")

    def __init__(self) -> None:
        self.plugins: dict[str, PerceptionPlugin] = {}
        self.disabled: set[str] = set()
        self.consecutive_failures = 0
        self.failure_log: list[dict[str, Any]] = []

    def register(self, plugin: PerceptionPlugin) -> None:
        # Hardening: cap registered plugins.
        if len(self.plugins) >= MAX_PLUGINS:
            raise PluginError(f"reader registry exceeds {MAX_PLUGINS} plugins")
        for attr in self.REQUIRED_ATTRIBUTES:
            if not getattr(plugin, attr, None):
                raise PluginError(
                    f"reader plugin missing required attribute {attr!r}"
                )
        if plugin.name in self.plugins:
            raise PluginError(f"reader plugin {plugin.name!r} already registered")
        self.plugins[plugin.name] = plugin

    def select(self, domain: str, modality: str | None = None) -> PerceptionPlugin | None:
        for name in sorted(self.plugins):
            plugin = self.plugins[name]
            if name in self.disabled:
                continue
            if domain not in list(plugin.supported_domains):
                continue
            if modality is not None and modality not in list(plugin.modalities):
                continue
            return plugin
        return None

    def read(
        self,
        domain: str,
        raw_input: Any,
        context: dict[str, Any] | None = None,
        modality: str | None = None,
    ) -> PerceptionResult:
        plugin = self.select(domain, modality)
        if plugin is None:
            raise PluginError(f"no reader plugin available for {domain!r}")
        try:
            result = plugin.read(raw_input, context or {})
        except Exception as exc:
            self.disabled.add(plugin.name)
            self._record_failure(plugin.name, f"{type(exc).__name__}: {exc}")
            raise PluginError(
                f"reader plugin {plugin.name!r} failed: {exc}"
            ) from exc

        if result.degraded or result.errors:
            self._record_failure(plugin.name, "; ".join(result.errors) or "degraded")
        else:
            self.consecutive_failures = 0
        return result

    def _record_failure(self, plugin_name: str, message: str) -> None:
        self.consecutive_failures += 1
        self.failure_log.append(
            {
                "plugin": plugin_name,
                "message": message,
                "consecutive_failures": self.consecutive_failures,
            }
        )
        # Hardening: cap failure_log size.
        if len(self.failure_log) > MAX_FAILURE_LOG:
            self.failure_log = self.failure_log[-MAX_FAILURE_LOG:]
        if self.consecutive_failures >= 3:
            raise FailSafeRequired(
                f"{self.consecutive_failures} consecutive perception failures; "
                "fail-safe required"
            )
        raise PerceptionError(message)
