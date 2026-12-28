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
"""Block 5: Memory system — episodes, associative index, agent/self models,
and Unknown Bucket (Sections 9.1-9.4).
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from core.policy import (
    AgentModel,
    AgentObservation,
    StrategyShift,
    derive_intentions,
)


# ---------------------------------------------------------------------------
# Episode (Section 9.1)
# ---------------------------------------------------------------------------


@dataclass
class Episode:
    id: str
    schema_version: int = 1
    timestamp: float = 0.0
    domain: str = ""
    mode: str = ""
    world_state_before_hash: str = ""
    world_state_after_hash: str = ""
    object_snapshot: list[dict[str, Any]] = field(default_factory=list)
    thought_chain: list[dict[str, Any]] = field(default_factory=list)
    agent_observations: list[dict[str, Any]] = field(default_factory=list)
    self_actions: list[dict[str, Any]] = field(default_factory=list)
    context_tags: list[str] = field(default_factory=list)
    outcome: str = "no_op"  # success | failure | abandoned | fail_safe | no_op
    rejection_reason: str | None = None
    concept_versions: dict[str, int] = field(default_factory=dict)
    decision_trace_id: str = ""
    supersedes: str | None = None




# ---------------------------------------------------------------------------
# Discrepancy log (Section 9.7)
# ---------------------------------------------------------------------------

DISCREPANCY_KINDS = frozenset(
    {
        "misclassification",
        "unknown_object",
        "unruled_concept",
        "prediction_error",
        "teacher_rejection",
        "constraint_contradiction",
        "constraint_override",
        "projection_error",
        "fail_safe",
        "reader_failure",
        "human_flag",
    }
)
DISCREPANCY_SEVERITIES = frozenset({"info", "warning", "critical"})
DISCREPANCY_STATUSES = frozenset({"open", "reviewed", "resolved", "dismissed"})
DISCREPANCY_RESOLUTION_KINDS = frozenset(
    {
        "teacher_rule",
        "concept_edit",
        "constraint_edit",
        "domain_code_edit",
        "no_action",
    }
)

# Universal hardening bounds.
MAX_DISCREPANCIES = 10000
MAX_DISCREPANCY_DEDUP_WINDOW = 512
MAX_DISCREPANCY_STRING = 2048
MAX_DISCREPANCY_COLLECTION = 128
MAX_DISCREPANCY_DEPTH = 4


def _sanitize_discrepancy_value(value: Any, depth: int = 0) -> Any:
    """Bound and JSON-normalize a discrepancy payload value."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if value == float("inf"):
            return "Infinity"
        if value == float("-inf"):
            return "-Infinity"
        return value
    if isinstance(value, str):
        return value[:MAX_DISCREPANCY_STRING]
    if depth >= MAX_DISCREPANCY_DEPTH:
        return str(value)[:MAX_DISCREPANCY_STRING]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= MAX_DISCREPANCY_COLLECTION:
                break
            result[str(key)[:256]] = _sanitize_discrepancy_value(
                item, depth + 1
            )
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        items: Any = (
            sorted(value, key=str)
            if isinstance(value, (set, frozenset))
            else value
        )
        result_list: list[Any] = []
        for index, item in enumerate(items):
            if index >= MAX_DISCREPANCY_COLLECTION:
                break
            result_list.append(_sanitize_discrepancy_value(item, depth + 1))
        return result_list
    return _sanitize_discrepancy_value(str(value), depth)


def _normalize_resolution(resolution: Any) -> dict[str, Any] | None:
    if resolution is None:
        return None
    if not isinstance(resolution, dict):
        raise ValueError("discrepancy resolution must be a dict or None")
    kind = resolution.get("kind")
    if kind not in DISCREPANCY_RESOLUTION_KINDS:
        raise ValueError(
            f"invalid discrepancy resolution kind {kind!r}; expected one of "
            f"{sorted(DISCREPANCY_RESOLUTION_KINDS)}"
        )
    normalized = _sanitize_discrepancy_value(dict(resolution))
    normalized["kind"] = str(kind)
    normalized.setdefault("ref", "")
    normalized.setdefault("note", "")
    return normalized


@dataclass
class Discrepancy:
    """One logged discrepancy for human review (Section 9.7)."""

    id: str
    schema_version: int = 1
    timestamp: float = 0.0
    domain: str = ""
    kind: str = "human_flag"  # see DISCREPANCY_KINDS
    severity: str = "warning"  # info | warning | critical
    episode_id: str | None = None
    decision_trace_id: str | None = None
    expected: dict[str, Any] | None = None
    actual: dict[str, Any] | None = None
    context: dict[str, Any] = field(default_factory=dict)
    status: str = "open"  # open | reviewed | resolved | dismissed
    resolution: dict[str, Any] | None = None
    reviewed_at: float | None = None
    reviewed_by: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("discrepancy id must be a non-empty string")
        if not isinstance(self.schema_version, int) or self.schema_version < 1:
            raise ValueError("discrepancy schema_version must be a positive int")
        if self.timestamp is None or float(self.timestamp) <= 0.0:
            self.timestamp = time.time()
        else:
            self.timestamp = float(self.timestamp)
        if not isinstance(self.domain, str) or not self.domain:
            raise ValueError("discrepancy domain must be a non-empty string")
        if self.kind not in DISCREPANCY_KINDS:
            raise ValueError(
                f"invalid discrepancy kind {self.kind!r}; expected one of "
                f"{sorted(DISCREPANCY_KINDS)}"
            )
        if self.severity not in DISCREPANCY_SEVERITIES:
            raise ValueError(
                f"invalid discrepancy severity {self.severity!r}"
            )
        if self.status not in DISCREPANCY_STATUSES:
            raise ValueError(f"invalid discrepancy status {self.status!r}")
        if self.episode_id == "":
            self.episode_id = None
        if self.episode_id is not None:
            self.episode_id = str(self.episode_id)
        if self.decision_trace_id == "":
            self.decision_trace_id = None
        if self.decision_trace_id is not None:
            self.decision_trace_id = str(self.decision_trace_id)
        if self.expected is not None and not isinstance(self.expected, dict):
            raise ValueError("discrepancy expected must be a dict or None")
        if self.actual is not None and not isinstance(self.actual, dict):
            raise ValueError("discrepancy actual must be a dict or None")
        if self.context is None:
            self.context = {}
        if not isinstance(self.context, dict):
            raise ValueError("discrepancy context must be a dict")
        self.resolution = _normalize_resolution(self.resolution)
        if self.reviewed_at is not None:
            self.reviewed_at = float(self.reviewed_at)
        if self.reviewed_by is not None:
            self.reviewed_by = str(self.reviewed_by)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "schema_version": self.schema_version,
            "timestamp": self.timestamp,
            "domain": self.domain,
            "kind": self.kind,
            "severity": self.severity,
            "episode_id": self.episode_id,
            "decision_trace_id": self.decision_trace_id,
            "expected": (
                _sanitize_discrepancy_value(self.expected)
                if self.expected is not None
                else None
            ),
            "actual": (
                _sanitize_discrepancy_value(self.actual)
                if self.actual is not None
                else None
            ),
            "context": _sanitize_discrepancy_value(self.context or {}),
            "status": self.status,
            "resolution": (
                _sanitize_discrepancy_value(self.resolution)
                if self.resolution is not None
                else None
            ),
            "reviewed_at": self.reviewed_at,
            "reviewed_by": self.reviewed_by,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Discrepancy":
        if not isinstance(data, dict):
            raise ValueError("discrepancy record must be a dict")
        raw_reviewed_at = data.get("reviewed_at")
        return cls(
            id=str(data.get("id", "")),
            schema_version=int(data.get("schema_version", 1) or 1),
            timestamp=float(data.get("timestamp", 0.0) or 0.0),
            domain=str(data.get("domain", "")),
            kind=str(data.get("kind", "")),
            severity=str(data.get("severity", "warning")),
            episode_id=data.get("episode_id"),
            decision_trace_id=data.get("decision_trace_id"),
            expected=data.get("expected"),
            actual=data.get("actual"),
            context=dict(data.get("context") or {}),
            status=str(data.get("status", "open")),
            resolution=data.get("resolution"),
            reviewed_at=(
                float(raw_reviewed_at)
                if raw_reviewed_at is not None
                else None
            ),
            reviewed_by=data.get("reviewed_by"),
        )


class DiscrepancyLog:
    """Bounded, deduplicated in-memory discrepancy log.

    Human actions (review, resolve, dismiss) mutate the in-memory record and
    invoke ``on_change`` so an append-only JSONL mirror can receive a fresh
    full snapshot of the same discrepancy id (latest snapshot wins on load).
    """

    def __init__(
        self,
        max_entries: int = MAX_DISCREPANCIES,
        dedup_window: int = MAX_DISCREPANCY_DEDUP_WINDOW,
        on_change: Any = None,
    ) -> None:
        self.entries: list[Discrepancy] = []
        self.max_entries = max(1, int(max_entries))
        self.dedup_window = max(1, int(dedup_window))
        self.on_change = on_change
        self._by_id: dict[str, Discrepancy] = {}
        self._counter = 0
        self.deduplicated_count = 0
        self.evicted_count = 0
        self.callback_errors = 0
        self.last_callback_error: str | None = None

    def _notify(self, record: Discrepancy) -> None:
        if not callable(self.on_change):
            return
        try:
            self.on_change(record)
        except Exception as exc:
            self.callback_errors += 1
            self.last_callback_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _dedup_key(record: Discrepancy) -> str:
        payload = {
            "domain": record.domain,
            "kind": record.kind,
            "episode_id": record.episode_id,
            "decision_trace_id": record.decision_trace_id,
            "expected": record.expected,
            "actual": record.actual,
            "context": record.context,
        }
        return json.dumps(
            payload, sort_keys=True, default=str, ensure_ascii=True
        )

    def load(self, records: list[Any]) -> None:
        """Replace current entries with loaded records (latest id wins)."""
        self.entries = []
        self._by_id = {}
        max_seen = 0
        for raw in records:
            record = (
                raw if isinstance(raw, Discrepancy) else Discrepancy.from_dict(raw)
            )
            if record.id in self._by_id:
                for index, existing in enumerate(self.entries):
                    if existing.id == record.id:
                        self.entries[index] = record
                        break
                self._by_id[record.id] = record
            else:
                self.entries.append(record)
                self._by_id[record.id] = record
            suffix = record.id.rsplit("_", 1)[-1]
            if suffix.isdigit():
                max_seen = max(max_seen, int(suffix))
        self._counter = max_seen
        while len(self.entries) > self.max_entries:
            evicted = self.entries.pop(0)
            self._by_id.pop(evicted.id, None)
            self.evicted_count += 1

    def log(
        self,
        domain: str,
        kind: str,
        severity: str = "warning",
        episode_id: str | None = None,
        decision_trace_id: str | None = None,
        expected: dict[str, Any] | None = None,
        actual: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> Discrepancy:
        if not isinstance(domain, str) or not domain:
            raise ValueError("discrepancy domain must be a non-empty string")
        if kind not in DISCREPANCY_KINDS:
            raise ValueError(
                f"invalid discrepancy kind {kind!r}; expected one of "
                f"{sorted(DISCREPANCY_KINDS)}"
            )
        if severity not in DISCREPANCY_SEVERITIES:
            raise ValueError(f"invalid discrepancy severity {severity!r}")
        if expected is not None and not isinstance(expected, dict):
            raise ValueError("discrepancy expected must be a dict or None")
        if actual is not None and not isinstance(actual, dict):
            raise ValueError("discrepancy actual must be a dict or None")
        if context is not None and not isinstance(context, dict):
            raise ValueError("discrepancy context must be a dict or None")
        safe_expected = (
            _sanitize_discrepancy_value(expected)
            if expected is not None
            else None
        )
        safe_actual = (
            _sanitize_discrepancy_value(actual) if actual is not None else None
        )
        safe_context = _sanitize_discrepancy_value(context or {})
        probe = Discrepancy(
            id="probe",
            domain=domain,
            kind=kind,
            severity=severity,
            episode_id=episode_id,
            decision_trace_id=decision_trace_id,
            expected=safe_expected,
            actual=safe_actual,
            context=safe_context,
            timestamp=timestamp if timestamp is not None else time.time(),
        )
        dedup_key = self._dedup_key(probe)
        for existing in self.entries[-self.dedup_window:]:
            if existing.status not in ("open", "reviewed"):
                continue
            if self._dedup_key(existing) == dedup_key:
                self.deduplicated_count += 1
                return existing
        self._counter += 1
        record = Discrepancy(
            id=f"disc_{self._counter:06d}",
            domain=domain,
            kind=kind,
            severity=severity,
            episode_id=episode_id,
            decision_trace_id=decision_trace_id,
            expected=safe_expected,
            actual=safe_actual,
            context=safe_context,
            timestamp=probe.timestamp,
        )
        self.entries.append(record)
        self._by_id[record.id] = record
        while len(self.entries) > self.max_entries:
            evicted = self.entries.pop(0)
            self._by_id.pop(evicted.id, None)
            self.evicted_count += 1
        self._notify(record)
        return record

    def get(self, discrepancy_id: str) -> Discrepancy | None:
        return self._by_id.get(discrepancy_id)

    def all(self) -> list[Discrepancy]:
        return list(self.entries)

    def open_discrepancies(self) -> list[Discrepancy]:
        return [record for record in self.entries if record.status == "open"]

    def mark_reviewed(
        self,
        discrepancy_id: str,
        reviewed_by: str = "human",
        note: str | None = None,
    ) -> Discrepancy | None:
        record = self._by_id.get(discrepancy_id)
        if record is None:
            return None
        if record.status != "open":
            raise ValueError(
                f"cannot mark discrepancy {discrepancy_id!r} reviewed from "
                f"status {record.status!r}"
            )
        record.status = "reviewed"
        record.reviewed_at = time.time()
        record.reviewed_by = str(reviewed_by or "human")
        if note:
            record.context = _sanitize_discrepancy_value(
                {**record.context, "review_note": str(note)}
            )
        self._notify(record)
        return record

    def resolve(
        self,
        discrepancy_id: str,
        resolution: dict[str, Any],
        reviewed_by: str | None = None,
    ) -> Discrepancy | None:
        record = self._by_id.get(discrepancy_id)
        if record is None:
            return None
        if record.status not in ("open", "reviewed"):
            raise ValueError(
                f"cannot resolve discrepancy {discrepancy_id!r} from "
                f"status {record.status!r}"
            )
        normalized = _normalize_resolution(resolution)
        if normalized is None:
            raise ValueError("resolution is required to resolve a discrepancy")
        record.status = "resolved"
        record.resolution = normalized
        record.reviewed_at = record.reviewed_at or time.time()
        record.reviewed_by = str(
            reviewed_by or record.reviewed_by or "human"
        )
        self._notify(record)
        return record

    def dismiss(
        self,
        discrepancy_id: str,
        note: str = "",
        reviewed_by: str | None = None,
    ) -> Discrepancy | None:
        record = self._by_id.get(discrepancy_id)
        if record is None:
            return None
        if record.status not in ("open", "reviewed"):
            raise ValueError(
                f"cannot dismiss discrepancy {discrepancy_id!r} from "
                f"status {record.status!r}"
            )
        record.status = "dismissed"
        record.resolution = _normalize_resolution(
            {"kind": "no_action", "ref": "", "note": str(note or "")}
        )
        record.reviewed_at = record.reviewed_at or time.time()
        record.reviewed_by = str(
            reviewed_by or record.reviewed_by or "human"
        )
        self._notify(record)
        return record

    def stats(self) -> dict[str, Any]:
        by_status = {status: 0 for status in sorted(DISCREPANCY_STATUSES)}
        by_kind = {kind: 0 for kind in sorted(DISCREPANCY_KINDS)}
        for record in self.entries:
            by_status[record.status] = by_status.get(record.status, 0) + 1
            by_kind[record.kind] = by_kind.get(record.kind, 0) + 1
        return {
            "total": len(self.entries),
            "max_entries": self.max_entries,
            "by_status": by_status,
            "by_kind": by_kind,
            "deduplicated": self.deduplicated_count,
            "evicted": self.evicted_count,
            "callback_errors": self.callback_errors,
        }

# ---------------------------------------------------------------------------
# Associative Index (Section 9.2)
# ---------------------------------------------------------------------------

KEY_WEIGHTS = {
    "concept": 1.0,
    "agent": 0.8,
    "state_hash": 0.7,
    "action": 0.6,
    "context": 0.6,
    "signature": 0.5,
    "mode": 0.5,
    "outcome": 0.4,
}

ACTIVATION_DECAY = 0.5
MAX_HOPS = 3
DEFAULT_TOP_K = 10
ACTIVATION_THRESHOLD = 0.2


def _quantize_vector(vector: list[float]) -> str:
    return ":".join(f"{round(float(v), 2):.2f}" for v in vector)


def _make_keys(episode: Episode) -> list[tuple[str, str]]:
    """Extract deterministic (key_type, key_value) pairs from an episode."""
    keys: list[tuple[str, str]] = []
    if episode.mode:
        keys.append(("mode", str(episode.mode)))
    if episode.outcome:
        keys.append(("outcome", str(episode.outcome)))
    for tag in episode.context_tags:
        if tag:
            keys.append(("context", str(tag)))
    for name in episode.concept_versions:
        if name:
            keys.append(("concept", str(name)))
    for obs in list(episode.agent_observations) + list(episode.self_actions):
        if not isinstance(obs, dict):
            continue
        agent_id = obs.get("agent_id")
        if agent_id:
            keys.append(("agent", str(agent_id)))
        action = obs.get("action")
        if action:
            keys.append(("action", str(action)))
    for snapshot in episode.object_snapshot:
        if not isinstance(snapshot, dict):
            continue
        concept = snapshot.get("class_name") or snapshot.get("concept")
        if concept and concept != "UNKNOWN":
            keys.append(("concept", str(concept)))
        signature = snapshot.get("signature")
        if isinstance(signature, dict):
            for channel in sorted(signature):
                vector = signature[channel]
                if isinstance(vector, (list, tuple)):
                    keys.append(
                        ("signature", f"{channel}:{_quantize_vector(list(vector))}")
                    )
    for chain_item in episode.thought_chain:
        if not isinstance(chain_item, dict):
            continue
        action = chain_item.get("action") or chain_item.get("schema")
        if action:
            keys.append(("action", str(action)))
        for key in ("concept", "concept_name"):
            if chain_item.get(key):
                keys.append(("concept", str(chain_item[key])))
    for hash_key in (
        episode.world_state_before_hash,
        episode.world_state_after_hash,
    ):
        if hash_key:
            keys.append(("state_hash", hash_key))
    # Deduplicate while preserving deterministic order.
    return list(dict.fromkeys(keys))


@dataclass
class _Posting:
    episode_id: str
    score: float


class AssociativeIndex:
    """In-memory associative index rebuilt from episodes at startup.

    Cannot drift from the episode store because it is derived entirely from
    episodes (Section 9.2).
    """

    def __init__(self) -> None:
        self._postings: dict[str, list[str]] = {}
        self._episodes: dict[str, Episode] = {}
        self._cooccurrence: dict[tuple[str, str], int] = {}
        self._adjacency: dict[str, dict[str, int]] = {}
        self.episode_count = 0

    def rebuild(self, episodes: list[Episode]) -> None:
        self._postings = {}
        self._episodes = {}
        self._cooccurrence = {}
        self._adjacency = {}
        self.episode_count = len(episodes)

        for ep in sorted(episodes, key=lambda e: (e.timestamp, e.id)):
            self._episodes[ep.id] = ep
            keys = _make_keys(ep)
            full_keys = [key_type + ":" + key_value for key_type, key_value in keys]
            for full_key in full_keys:
                posting = self._postings.setdefault(full_key, [])
                if ep.id not in posting:
                    posting.append(ep.id)
            for i in range(len(full_keys)):
                for j in range(i + 1, len(full_keys)):
                    a, b = sorted((full_keys[i], full_keys[j]))
                    pair = (a, b)
                    self._cooccurrence[pair] = self._cooccurrence.get(pair, 0) + 1
                    self._adjacency.setdefault(a, {})[b] = (
                        self._adjacency.setdefault(a, {}).get(b, 0) + 1
                    )
                    self._adjacency.setdefault(b, {})[a] = (
                        self._adjacency.setdefault(b, {}).get(a, 0) + 1
                    )

    def add_episode(self, episode: Episode) -> None:
        """Incrementally add one episode to the index (hardening).

        Avoids a full rebuild when a single new episode arrives.
        """
        if episode.id in self._episodes:
            return  # dedup: never index the same episode twice
        self._episodes[episode.id] = episode
        self.episode_count = len(self._episodes)
        keys = _make_keys(episode)
        full_keys = [key_type + ":" + key_value for key_type, key_value in keys]
        for full_key in full_keys:
            posting = self._postings.setdefault(full_key, [])
            if episode.id not in posting:
                posting.append(episode.id)
        for i in range(len(full_keys)):
            for j in range(i + 1, len(full_keys)):
                a, b = sorted((full_keys[i], full_keys[j]))
                pair = (a, b)
                self._cooccurrence[pair] = self._cooccurrence.get(pair, 0) + 1
                self._adjacency.setdefault(a, {})[b] = (
                    self._adjacency.setdefault(a, {}).get(b, 0) + 1
                )
                self._adjacency.setdefault(b, {})[a] = (
                    self._adjacency.setdefault(b, {}).get(a, 0) + 1
                )

    def clear(self) -> None:
        """Clear all index entries (hardening)."""
        self._postings.clear()
        self._episodes.clear()
        self._cooccurrence.clear()
        self._adjacency.clear()
        self.episode_count = 0

    def stats(self) -> dict[str, Any]:
        """Return index diagnostics (hardening)."""
        return {
            "episode_count": self.episode_count,
            "posting_keys": len(self._postings),
            "cooccurrence_pairs": len(self._cooccurrence),
            "adjacency_nodes": len(self._adjacency),
        }

    def _key_score(self, key_type: str) -> float:
        return KEY_WEIGHTS.get(key_type, 0.5)

    def _spread_activation_paths(
        self,
        seed_scores: dict[str, float],
        decay: float = ACTIVATION_DECAY,
        max_hops: int = MAX_HOPS,
    ) -> tuple[dict[str, float], dict[str, tuple[str, int]]]:
        """Spread key activation with decay 0.5, max 3 hops.

        Activation at a node is the maximum over incoming paths, never the sum.
        ``origins[target] = (seed_key, hops_from_seed)``.
        """
        scores: dict[str, float] = {
            key: float(score) for key, score in seed_scores.items() if score > 0.0
        }
        origins: dict[str, tuple[str, int]] = {
            key: (key, 0) for key in seed_scores
        }
        frontier: dict[str, float] = dict(scores)
        for hop in range(1, max_hops + 1):
            next_frontier: dict[str, float] = {}
            for key, score in sorted(frontier.items()):
                for target in sorted(self._adjacency.get(key, {})):
                    new_score = score * decay
                    if new_score <= scores.get(target, 0.0) + 1e-12:
                        continue
                    scores[target] = new_score
                    seed_key = origins.get(key, (key, 0))[0]
                    origins[target] = (seed_key, hop)
                    if new_score > next_frontier.get(target, 0.0):
                        next_frontier[target] = new_score
            frontier = next_frontier
            if not frontier:
                break
        return scores, origins

    def _spread_activation(
        self,
        seed_scores: dict[str, float],
        decay: float = ACTIVATION_DECAY,
        max_hops: int = MAX_HOPS,
    ) -> dict[str, float]:
        """Spread activation through co-occurrence links."""
        scores, _origins = self._spread_activation_paths(seed_scores, decay, max_hops)
        return scores

    def query(
        self,
        keys: list[tuple[str, str]],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[tuple[Episode, float, list[dict[str, Any]]]]:
        """Return top-K episodes with activation paths.

        Returns ``[(episode, score, activation_path)]`` sorted by score desc,
        timestamp desc, episode id.
        """
        seed_scores: dict[str, float] = {}
        for key_type, key_value in keys:
            if not key_value:
                continue
            full_key = f"{key_type}:{key_value}"
            seed_scores[full_key] = max(
                seed_scores.get(full_key, 0.0), self._key_score(key_type)
            )

        if not seed_scores:
            return []

        episode_scores: dict[str, float] = {}
        paths: dict[str, list[dict[str, Any]]] = {}

        # Direct key matches: weighted sum of matching keys.
        for full_key, weight in sorted(seed_scores.items()):
            for ep_id in self._postings.get(full_key, []):
                if ep_id not in self._episodes:
                    continue
                episode_scores[ep_id] = episode_scores.get(ep_id, 0.0) + weight
                paths.setdefault(ep_id, []).append(
                    {
                        "key": full_key,
                        "from": full_key,
                        "to": ep_id,
                        "hop": 0,
                        "score": round(weight, 6),
                        "link_type": "direct",
                    }
                )

        # Activation spread through co-occurrence links.
        key_scores, origins = self._spread_activation_paths(seed_scores)
        for key in sorted(key_scores):
            if key in seed_scores:
                continue
            score = key_scores[key]
            key_type = key.split(":", 1)[0]
            weight = self._key_score(key_type)
            contribution = score * weight
            if contribution <= ACTIVATION_THRESHOLD:
                continue
            seed_key, hop = origins.get(key, (key, 1))
            for ep_id in self._postings.get(key, []):
                if ep_id not in self._episodes:
                    continue
                episode_scores[ep_id] = episode_scores.get(ep_id, 0.0) + contribution
                paths.setdefault(ep_id, []).append(
                    {
                        "key": key,
                        "from": seed_key,
                        "to": ep_id,
                        "hop": hop,
                        "score": round(contribution, 6),
                        "link_type": "cooccurrence",
                    }
                )

        results: list[tuple[Episode, float, list[dict[str, Any]]]] = []
        for ep_id, score in episode_scores.items():
            if score < ACTIVATION_THRESHOLD:
                continue
            ep = self._episodes.get(ep_id)
            if ep is None:
                continue
            path = sorted(
                paths.get(ep_id, []),
                key=lambda item: (
                    item.get("hop", 0),
                    item.get("key", ""),
                    item.get("from", ""),
                ),
            )
            results.append((ep, score, path))

        results.sort(key=lambda item: (-item[1], -item[0].timestamp, item[0].id))
        return results[:top_k]


# ---------------------------------------------------------------------------
# Agent and self models (Section 9.3, Section 8.5)
# ---------------------------------------------------------------------------
# AgentModel / AgentObservation / StrategyShift are shared with core.policy
# and re-exported here for Block 5 callers.

# ---------------------------------------------------------------------------
# Unknown Bucket (Section 9.4)
# ---------------------------------------------------------------------------


@dataclass
class UnknownCluster:
    cluster_id: str
    count: int = 0
    mean_signature: dict[str, list[float]] = field(default_factory=dict)
    variance: float = 0.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    sample_ids: list[str] = field(default_factory=list)
    status: str = "collecting"  # collecting | ready | taught | archived
    taught: bool = False


def signature_distance(
    a_signature: dict[str, list[float] | None],
    b_signature: dict[str, list[float] | None],
) -> float:
    """Distance between two signatures (Section 9.4)."""
    shared = [
        k
        for k in a_signature
        if k in b_signature
        and a_signature[k] is not None
        and b_signature[k] is not None
    ]
    if not shared:
        return 1.0
    total = 0.0
    for k in shared:
        va = a_signature[k]
        vb = b_signature[k]
        assert va is not None and vb is not None
        if len(va) != len(vb):
            continue
        if not va:
            continue
        total += math.sqrt(
            sum((float(x) - float(y)) ** 2 for x, y in zip(va, vb)) / len(va)
        )
    return total / len(shared)


def _mean_signature(signatures: list[dict[str, list[float] | None]]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    if not signatures:
        return result
    channels: set[str] = set()
    for sig in signatures:
        channels.update(sig.keys())
    for channel in sorted(channels):
        vectors = [
            sig[channel]
            for sig in signatures
            if sig.get(channel) is not None
        ]
        if not vectors:
            continue
        vectors = [list(v) for v in vectors if v is not None]
        length = min(len(v) for v in vectors)
        if length <= 0:
            continue
        result[channel] = [
            sum(float(v[i]) for v in vectors) / len(vectors)
            for i in range(length)
        ]
    return result


def _cluster_variance(
    signatures: list[dict[str, list[float] | None]],
    mean: dict[str, list[float]],
) -> float:
    if not signatures:
        return 0.0
    total = 0.0
    for sig in signatures:
        distance = signature_distance(sig, mean)
        total += distance * distance
    return total / len(signatures)


class UnknownBucket:
    """Leader clustering for unrecognized objects (Section 9.4).

    Parameters:
        radius: max distance for an item to join a cluster (default 0.2).
        max_clusters: hard cap on active clusters; merge two closest when exceeded.
        ready_for_teaching: cluster becomes 'ready' at this count.
    """

    def __init__(
        self,
        radius: float = 0.2,
        max_clusters: int = 100,
        ready_for_teaching: int = 3,
    ) -> None:
        self.radius = radius
        self.max_clusters = max_clusters
        self.ready_for_teaching = ready_for_teaching
        self.clusters: list[UnknownCluster] = []
        self._item_cluster: dict[str, str] = {}
        self._samples: dict[str, dict[str, list[float] | None]] = {}
        self._items: dict[str, dict[str, Any]] = {}
        self._cluster_counter = 0

    def _comparison(self, item: dict[str, Any]) -> dict[str, list[float] | None]:
        signature = item.get("signature")
        if signature:
            return {
                key: (list(value) if value is not None else None)
                for key, value in signature.items()
            }
        for key in ("feature_vector", "comparison", "domain_state_signature"):
            value = item.get(key)
            if isinstance(value, dict) and value:
                return {
                    name: (
                        [float(x) for x in vec]
                        if isinstance(vec, (list, tuple))
                        else None
                    )
                    for name, vec in value.items()
                }
        state = item.get("domain_state")
        if isinstance(state, dict) and state:
            comparison: dict[str, list[float] | None] = {}
            for name in sorted(state):
                value = state[name]
                if isinstance(value, (list, tuple)):
                    try:
                        comparison[name] = [float(x) for x in value]
                    except (TypeError, ValueError):
                        comparison[name] = None
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    comparison[name] = [float(value)]
            if comparison:
                return comparison
        return {}

    def _cluster_mean(self, cluster: UnknownCluster) -> dict[str, list[float]]:
        return cluster.mean_signature

    def _new_cluster_id(self) -> str:
        self._cluster_counter += 1
        return f"cluster_{self._cluster_counter:04d}"

    def _find_cluster(self, cluster_id: str) -> UnknownCluster | None:
        for cluster in self.clusters:
            if cluster.cluster_id == cluster_id:
                return cluster
        return None

    def _refresh_cluster_stats(self, cluster: UnknownCluster) -> None:
        signatures = [
            self._samples[sample_id]
            for sample_id in cluster.sample_ids
            if sample_id in self._samples
        ]
        cluster.mean_signature = _mean_signature(signatures)
        cluster.variance = _cluster_variance(signatures, cluster.mean_signature)

    def add(self, item: dict[str, Any]) -> str:
        """Add an item to the bucket. Returns the cluster id it joined."""
        comparison = self._comparison(item)
        item_id = str(item.get("id", str(uuid.uuid4())))

        existing_id = self._item_cluster.get(item_id)
        if existing_id is not None:
            existing = self._find_cluster(existing_id)
            if existing is not None and existing.status not in ("archived", "taught"):
                return existing.cluster_id
            self._item_cluster.pop(item_id, None)

        best_cluster: UnknownCluster | None = None
        best_distance: float | None = None
        for cluster in sorted(self.clusters, key=lambda c: c.cluster_id):
            if cluster.status in ("archived", "taught"):
                continue
            distance = signature_distance(comparison, self._cluster_mean(cluster))
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_cluster = cluster

        timestamp = float(item.get("timestamp", time.time()))
        self._items[item_id] = dict(item)
        if (
            best_cluster is not None
            and best_distance is not None
            and best_distance <= self.radius
        ):
            best_cluster.count += 1
            best_cluster.sample_ids.append(item_id)
            best_cluster.last_seen = timestamp
            self._samples[item_id] = comparison
            self._item_cluster[item_id] = best_cluster.cluster_id
            self._refresh_cluster_stats(best_cluster)
        else:
            new_cluster = UnknownCluster(
                cluster_id=self._new_cluster_id(),
                count=1,
                mean_signature={
                    k: list(v) for k, v in comparison.items() if v is not None
                },
                variance=0.0,
                first_seen=timestamp,
                last_seen=timestamp,
                sample_ids=[item_id],
                status="collecting",
            )
            self.clusters.append(new_cluster)
            self._samples[item_id] = comparison
            self._item_cluster[item_id] = new_cluster.cluster_id
            best_cluster = new_cluster

        self._update_status(best_cluster)

        # Cap active clusters; archived clusters are retained for history.
        active = [
            cluster
            for cluster in self.clusters
            if cluster.status not in ("archived", "taught")
        ]
        while len(active) > self.max_clusters:
            self._merge_two_closest()
            active = [
                cluster
                for cluster in self.clusters
                if cluster.status not in ("archived", "taught")
            ]

        # Split high-variance large clusters.
        for cluster in list(self.clusters):
            if (
                cluster.status not in ("archived", "taught")
                and cluster.count >= 50
                and cluster.variance > 0.1
            ):
                self._split_cluster(cluster)

        return self._item_cluster.get(item_id, best_cluster.cluster_id)

    def _update_status(self, cluster: UnknownCluster) -> None:
        if cluster.status in ("archived", "taught"):
            return
        if cluster.status == "collecting" and cluster.count >= self.ready_for_teaching:
            cluster.status = "ready"

    def mark_taught(self, cluster_id: str) -> UnknownCluster | None:
        """Teach/archive a cluster after a concept is created (Section 9.4)."""
        cluster = self._find_cluster(cluster_id)
        if cluster is None:
            return None
        cluster.taught = True
        cluster.status = "archived"
        return cluster

    def cluster_members(self, cluster_id: str) -> list[dict[str, Any]]:
        """Return copies of the original items in a cluster (for teaching)."""
        cluster = self._find_cluster(cluster_id)
        if cluster is None:
            return []
        return [
            dict(self._items[sid])
            for sid in cluster.sample_ids
            if sid in self._items
        ]

    def _merge_two_closest(self) -> None:
        active = sorted(
            (
                cluster
                for cluster in self.clusters
                if cluster.status not in ("archived", "taught")
            ),
            key=lambda c: c.cluster_id,
        )
        if len(active) < 2:
            return
        active = sorted(
            (
                cluster
                for cluster in self.clusters
                if cluster.status not in ("archived", "taught")
            ),
            key=lambda c: c.cluster_id,
        )
        if len(active) < 2:
            return
        best_pair: tuple[int, int] | None = None
        best_distance: float | None = None
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                d = signature_distance(
                    self._cluster_mean(active[i]),
                    self._cluster_mean(active[j]),
                )
                if best_distance is None or d < best_distance:
                    best_distance = d
                    best_pair = (i, j)
        if best_pair is None:
            return
        i, j = best_pair
        c1, c2 = active[i], active[j]
        total = c1.count + c2.count

        # Merge cluster contents and remap every sample mapping.
        c1.sample_ids.extend(c2.sample_ids)
        c1.count = total
        c1.last_seen = max(c1.last_seen, c2.last_seen)
        for sample_id in c2.sample_ids:
            self._item_cluster[sample_id] = c1.cluster_id
        self._refresh_cluster_stats(c1)
        c2.status = "archived"

    def _nearest_center(
        self,
        sig: dict[str, list[float] | None],
        centers: list[dict[str, list[float]]],
    ) -> int:
        distances = [signature_distance(sig, center) for center in centers]
        if distances[0] <= distances[1]:
            return 0
        return 1

    def _split_cluster(self, cluster: UnknownCluster) -> list[UnknownCluster]:
        """Deterministic 2-means split using the two farthest samples as centers."""
        sample_ids = list(cluster.sample_ids)
        if len(sample_ids) < 2:
            return []
        signatures = {
            sid: self._samples[sid]
            for sid in sample_ids
            if sid in self._samples
        }
        if len(signatures) < 2:
            return []

        # Find deterministic farthest pair.
        farthest: tuple[str, str] | None = None
        farthest_distance = -1.0
        ids = sorted(signatures)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                distance = signature_distance(signatures[ids[i]], signatures[ids[j]])
                if distance > farthest_distance:
                    farthest_distance = distance
                    farthest = (ids[i], ids[j])
        if farthest is None:
            return []

        centers = [
            {k: list(v) for k, v in signatures[farthest[0]].items() if v is not None},
            {k: list(v) for k, v in signatures[farthest[1]].items() if v is not None},
        ]
        assignments: dict[str, int] = {}
        for _iteration in range(8):
            new_assignments = {
                sid: self._nearest_center(signatures[sid], centers)
                for sid in ids
            }
            if new_assignments == assignments:
                break
            assignments = new_assignments
            group0 = [signatures[sid] for sid in ids if assignments[sid] == 0]
            group1 = [signatures[sid] for sid in ids if assignments[sid] == 1]
            if not group0 or not group1:
                # Degenerate: split sorted ids in half.
                half = len(ids) // 2
                assignments = {
                    sid: (0 if index < half else 1)
                    for index, sid in enumerate(ids)
                }
                group0 = [signatures[sid] for sid in ids if assignments[sid] == 0]
                group1 = [signatures[sid] for sid in ids if assignments[sid] == 1]
            centers = [_mean_signature(group0), _mean_signature(group1)]

        old_id = cluster.cluster_id
        cluster.status = "archived"
        new_clusters: list[UnknownCluster] = []
        for group_index in (0, 1):
            members = [sid for sid in ids if assignments[sid] == group_index]
            if not members:
                continue
            mean = _mean_signature([signatures[sid] for sid in members])
            new_cluster = UnknownCluster(
                cluster_id=self._new_cluster_id(),
                count=len(members),
                mean_signature=mean,
                variance=_cluster_variance(
                    [signatures[sid] for sid in members], mean
                ),
                first_seen=cluster.first_seen,
                last_seen=cluster.last_seen,
                sample_ids=members,
                status="collecting",
            )
            for sid in members:
                self._item_cluster[sid] = new_cluster.cluster_id
            self.clusters.append(new_cluster)
            self._update_status(new_cluster)
            new_clusters.append(new_cluster)
        # Preserve historical samples on the archived original.
        cluster.sample_ids = list(sample_ids)
        return new_clusters

    def ready_clusters(self) -> list[UnknownCluster]:
        return [c for c in self.clusters if c.status == "ready"]


# ---------------------------------------------------------------------------
# Memory System (ties everything together)
# ---------------------------------------------------------------------------


class MemorySystem:
    def __init__(
        self,
        max_episodes: int = 100000,
        max_episode_age_seconds: float | None = None,
        discrepancy_log_path: str | None = None,
        max_discrepancies: int = MAX_DISCREPANCIES,
    ) -> None:
        self.episodes: list[Episode] = []
        self.index = AssociativeIndex()
        self.agent_models: dict[str, AgentModel] = {}
        self.bucket = UnknownBucket()
        self.max_episodes = int(max_episodes)
        self.max_episode_age_seconds = (
            float(max_episode_age_seconds) if max_episode_age_seconds else None
        )
        self._evicted_count = 0
        self.discrepancy_log_path = discrepancy_log_path
        self.discrepancy_persistence_errors = 0
        self.discrepancy_load_error: str | None = None
        self.discrepancies = DiscrepancyLog(
            max_entries=max_discrepancies,
            on_change=self._persist_discrepancy,
        )
        if discrepancy_log_path:
            try:
                from core.persistence import load_discrepancies

                self.discrepancies.load(
                    load_discrepancies(str(discrepancy_log_path))
                )
            except Exception as exc:
                self.discrepancy_load_error = f"{type(exc).__name__}: {exc}"

    def _persist_discrepancy(self, record: Discrepancy) -> None:
        """Append-only disk mirror; failures never affect decisions."""
        if not self.discrepancy_log_path:
            return
        try:
            from core.persistence import append_discrepancy

            append_discrepancy(self.discrepancy_log_path, record.to_dict())
        except Exception:
            self.discrepancy_persistence_errors += 1

    def _evict_if_needed(self) -> bool:
        """Evict expired/oldest episodes; return True if anything was removed."""
        evicted = False
        while len(self.episodes) > self.max_episodes:
            self.episodes.pop(0)
            self._evicted_count += 1
            evicted = True
        if self.max_episode_age_seconds is not None:
            now = time.time()
            cutoff = now - self.max_episode_age_seconds
            surviving: list[Episode] = []
            for ep in self.episodes:
                if ep.timestamp >= cutoff:
                    surviving.append(ep)
                else:
                    self._evicted_count += 1
                    evicted = True
            self.episodes = surviving
        return evicted

    def _update_models_from_episode(self, episode: Episode) -> None:
        for observation in episode.agent_observations:
            if not isinstance(observation, dict):
                continue
            agent_id = observation.get("agent_id")
            if not agent_id:
                continue
            self.observe(
                str(agent_id),
                str(observation.get("state_hash", "")),
                str(observation.get("action", "")),
                str(observation.get("outcome", episode.outcome)),
                pattern_key=observation.get("pattern_key"),
                step=observation.get("step"),
                episode_id=episode.id,
                domain=episode.domain or "unknown",
                decision_trace_id=episode.decision_trace_id or None,
            )
        for action in episode.self_actions:
            if not isinstance(action, dict):
                continue
            agent_id = action.get("agent_id", "ego")
            if not agent_id:
                continue
            self.observe(
                str(agent_id),
                str(action.get("state_hash", episode.world_state_before_hash)),
                str(action.get("action", action.get("schema", ""))),
                str(action.get("outcome", episode.outcome)),
                pattern_key=action.get("pattern_key"),
                step=action.get("step"),
                episode_id=episode.id,
                domain=episode.domain or "unknown",
                decision_trace_id=episode.decision_trace_id or None,
            )

    def add_episode(self, episode: Episode) -> None:
        self.episodes.append(episode)
        self._update_models_from_episode(episode)
        # Incremental index update while nothing is evicted; rebuild on
        # eviction so postings/co-occurrence never retain evicted episodes.
        if self._evict_if_needed():
            self.index.rebuild(self.episodes)
        else:
            self.index.add_episode(episode)

    def add_episodes(self, episodes: list[Episode]) -> None:
        for episode in episodes:
            self.episodes.append(episode)
            self._update_models_from_episode(episode)
        # Single rebuild after batch load is cheaper than N incremental adds.
        self._evict_if_needed()
        self.index.rebuild(self.episodes)

    def stats(self) -> dict[str, Any]:
        """Return memory diagnostics (hardening)."""
        return {
            "episode_count": len(self.episodes),
            "max_episodes": self.max_episodes,
            "evicted_count": self._evicted_count,
            "agent_model_count": len(self.agent_models),
            "bucket_cluster_count": len(self.bucket.clusters),
            "discrepancy_count": len(self.discrepancies.entries),
            "open_discrepancy_count": len(
                self.discrepancies.open_discrepancies()
            ),
            "discrepancy_persistence_errors": self.discrepancy_persistence_errors,
            "index_stats": self.index.stats(),
        }

    def get_agent_model(self, agent_id: str) -> AgentModel:
        if agent_id not in self.agent_models:
            kind = "ego" if agent_id == "ego" else "opponent"
            self.agent_models[agent_id] = AgentModel(agent_id=agent_id, kind=kind)
        return self.agent_models[agent_id]

    def observe(
        self,
        agent_id: str,
        state_hash: str,
        action: str,
        outcome: str,
        pattern_key: str | None = None,
        step: int | None = None,
        episode_id: str = "",
        domain: str = "",
        decision_trace_id: str | None = None,
    ) -> None:
        model = self.get_agent_model(agent_id)
        prediction_info = model.add_observation(
            state_hash,
            action,
            outcome,
            pattern_key=pattern_key,
            step=step,
            episode_id=episode_id,
        )
        if (
            isinstance(prediction_info, dict)
            and prediction_info.get("mismatch")
        ):
            try:
                self.log_discrepancy(
                    domain=domain or "unknown",
                    kind="prediction_error",
                    severity="warning",
                    episode_id=(
                        episode_id
                        or prediction_info.get("episode_id")
                        or None
                    ),
                    decision_trace_id=decision_trace_id,
                    expected={
                        "action": prediction_info.get("predicted"),
                    },
                    actual={"action": action},
                    context={
                        "agent_id": agent_id,
                        "state_hash": state_hash,
                        "pattern_key": pattern_key or state_hash,
                        "outcome": outcome,
                        "step": step,
                        "strategy_shift": bool(
                            prediction_info.get("strategy_shift", False)
                        ),
                    },
                )
            except Exception:
                pass

    def predict_action(
        self,
        agent_id: str,
        state_hash: str,
        step: int | None = None,
        fallback: str | None = None,
        fallback_predictor: Any = None,
        pattern_key: str | None = None,
    ) -> str | None:
        model = self.get_agent_model(agent_id)
        return model.predict(
            state_hash,
            step=step,
            fallback=fallback,
            fallback_predictor=fallback_predictor,
            pattern_key=pattern_key,
        )

    # -- discrepancy log (Section 9.7) ------------------------------------

    def log_discrepancy(
        self,
        domain: str,
        kind: str,
        severity: str = "warning",
        episode_id: str | None = None,
        decision_trace_id: str | None = None,
        expected: dict[str, Any] | None = None,
        actual: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> Discrepancy:
        """Append a discrepancy for human review; never changes behavior."""
        return self.discrepancies.log(
            domain=domain,
            kind=kind,
            severity=severity,
            episode_id=episode_id,
            decision_trace_id=decision_trace_id,
            expected=expected,
            actual=actual,
            context=context,
        )

    def flag_discrepancy(
        self,
        domain: str,
        episode_id: str | None = None,
        decision_trace_id: str | None = None,
        expected: dict[str, Any] | None = None,
        actual: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        severity: str = "warning",
    ) -> Discrepancy:
        """Human-flag a decision or classification as wrong (kind=human_flag)."""
        return self.log_discrepancy(
            domain=domain,
            kind="human_flag",
            severity=severity,
            episode_id=episode_id,
            decision_trace_id=decision_trace_id,
            expected=expected,
            actual=actual,
            context=context,
        )

    def get_discrepancy(self, discrepancy_id: str) -> Discrepancy | None:
        return self.discrepancies.get(discrepancy_id)

    def open_discrepancies(self) -> list[Discrepancy]:
        return self.discrepancies.open_discrepancies()

    def review_discrepancy(
        self,
        discrepancy_id: str,
        reviewed_by: str = "human",
        note: str | None = None,
    ) -> Discrepancy | None:
        return self.discrepancies.mark_reviewed(
            discrepancy_id, reviewed_by=reviewed_by, note=note
        )

    def resolve_discrepancy(
        self,
        discrepancy_id: str,
        resolution: dict[str, Any],
        reviewed_by: str | None = None,
    ) -> Discrepancy | None:
        return self.discrepancies.resolve(
            discrepancy_id, resolution, reviewed_by=reviewed_by
        )

    def dismiss_discrepancy(
        self,
        discrepancy_id: str,
        note: str = "",
        reviewed_by: str | None = None,
    ) -> Discrepancy | None:
        return self.discrepancies.dismiss(
            discrepancy_id, note=note, reviewed_by=reviewed_by
        )

    def query_memory(
        self, keys: list[tuple[str, str]], top_k: int = DEFAULT_TOP_K
    ) -> list[tuple[Episode, float, list[dict[str, Any]]]]:
        return self.index.query(keys, top_k)

    def add_to_bucket(self, item: dict[str, Any]) -> str:
        return self.bucket.add(item)
