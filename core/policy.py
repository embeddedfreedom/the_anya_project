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
"""Block 4: agent policy, prediction, and derived intentions (Section 8.5).

Policy prediction is deliberately classical and auditable:

1. exact pattern -> most frequent action with confidence count / total;
2. optional near pattern (profile supplied metric) -> nearest key within limit
   with confidence multiplied by 0.8;
3. fallback -> most frequent overall action or a supplied predictor;
4. exploration -> fallback while ``step < exploration_until``.

Two consecutive prediction mistakes log a strategy shift and enter a short
exploration window.  No learned weights, embeddings, or gradients are used.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

# Universal hardening bounds (Section 19: resource safety under load).
MAX_OBSERVATIONS = 10000
MAX_PATTERN_TABLE_ENTRIES = 5000
MAX_STRATEGY_SHIFTS = 1000
MAX_NEAREST_SCAN = 2000
PREDICTION_CONFIDENCE_FLOOR = 0.0
PREDICTION_CONFIDENCE_CAP = 1.0


@dataclass
class AgentObservation:
    state_hash: str
    action: str
    outcome: str
    timestamp: float = 0.0
    pattern_key: str | None = None


@dataclass
class StrategyShift:
    old_pattern: str
    new_pattern: str
    episode_id: str
    timestamp: float = 0.0

    @property
    def from_pattern(self) -> str:
        return self.old_pattern

    @property
    def to_pattern(self) -> str:
        return self.new_pattern

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_pattern": self.old_pattern,
            "new_pattern": self.new_pattern,
            "from_pattern": self.old_pattern,
            "to_pattern": self.new_pattern,
            "episode_id": self.episode_id,
            "timestamp": self.timestamp,
        }


@dataclass
class AgentModel:
    agent_id: str
    kind: str = "opponent"  # ego | opponent | other
    observations: list[AgentObservation] = field(default_factory=list)
    pattern_counts: dict[str, int] = field(default_factory=dict)
    outcome_counts: dict[str, int] = field(default_factory=dict)
    prediction_accuracy: float = 0.0
    strategy_shifts: list[StrategyShift] = field(default_factory=list)
    last_updated: float = 0.0

    # Section 8.5 policy state.
    pattern_table: dict[str, dict[str, Any]] = field(default_factory=dict)
    exploration_until: int | None = None
    prediction_basis: str = "fallback"
    prediction_confidence: float = 0.0
    prediction_total: int = 0
    prediction_correct: int = 0
    near_metric: Callable[[str, str], float] | None = None
    near_limit: float | None = None
    _pending_prediction: str | None = field(default=None, repr=False)
    _pending_state_hash: str | None = field(default=None, repr=False)
    _pending_episode_id: str = field(default="", repr=False)
    _pending_pattern_key: str | None = field(default=None, repr=False)
    _consecutive_wrong: int = field(default=0, repr=False)

    # -- observation updates ------------------------------------------------

    def add_observation(
        self,
        state_hash: str,
        action: str,
        outcome: str,
        pattern_key: str | None = None,
        step: int | None = None,
        episode_id: str = "",
    ) -> dict[str, Any] | None:
        key = pattern_key or state_hash
        prediction_info: dict[str, Any] | None = None
        now = time.time()
        self.observations.append(
            AgentObservation(
                state_hash=state_hash,
                action=action,
                outcome=outcome,
                timestamp=now,
                pattern_key=key,
            )
        )
        # Hardening: cap observations list to prevent unbounded growth.
        if len(self.observations) > MAX_OBSERVATIONS:
            self.observations = self.observations[-MAX_OBSERVATIONS:]
        self.pattern_counts[action] = self.pattern_counts.get(action, 0) + 1
        self.outcome_counts[outcome] = self.outcome_counts.get(outcome, 0) + 1
        entry = self.pattern_table.setdefault(
            key,
            {"action_counts": {}, "outcome_counts": {}, "last_seen": now},
        )
        entry["action_counts"][action] = entry["action_counts"].get(action, 0) + 1
        entry["outcome_counts"][outcome] = (
            entry["outcome_counts"].get(outcome, 0) + 1
        )
        entry["last_seen"] = now
        # Hardening: cap pattern_table entries.
        if len(self.pattern_table) > MAX_PATTERN_TABLE_ENTRIES:
            oldest_key = min(
                self.pattern_table,
                key=lambda k: self.pattern_table[k].get("last_seen", 0.0),
            )
            self.pattern_table.pop(oldest_key, None)

        if self._pending_prediction is not None:
            predicted = self._pending_prediction
            pending_episode_id = self._pending_episode_id
            shift_triggered = False
            self.prediction_total += 1
            if predicted == action:
                self.prediction_correct += 1
                self._consecutive_wrong = 0
            else:
                self._consecutive_wrong += 1
                if self._consecutive_wrong >= 2:
                    shift_episode = episode_id or pending_episode_id or ""
                    self.record_strategy_shift(
                        predicted,
                        action,
                        shift_episode,
                    )
                    index = step if step is not None else len(self.observations)
                    self.exploration_until = index + 5
                    self._consecutive_wrong = 0
                    shift_triggered = True
            self.prediction_accuracy = (
                self.prediction_correct / self.prediction_total
                if self.prediction_total
                else 0.0
            )
            prediction_info = {
                "predicted": predicted,
                "actual": action,
                "mismatch": predicted != action,
                "episode_id": episode_id or pending_episode_id,
                "strategy_shift": shift_triggered,
                "state_hash": state_hash,
                "pattern_key": key,
            }
            self._pending_prediction = None
            self._pending_state_hash = None
            self._pending_episode_id = ""
            self._pending_pattern_key = None
        self.last_updated = now
        return prediction_info

    def note_prediction(
        self,
        state_hash: str,
        action: str | None,
        episode_id: str = "",
    ) -> None:
        """Record the prediction shown to the engine for shift detection."""
        self._pending_state_hash = state_hash
        self._pending_prediction = action
        self._pending_episode_id = episode_id

    # -- prediction helpers -------------------------------------------------

    @staticmethod
    def _mode_action(counts: dict[str, int]) -> str | None:
        if not counts:
            return None
        return min(counts, key=lambda action: (-counts[action], action))

    def _fallback_action(self) -> str | None:
        return self._mode_action(self.pattern_counts)

    def _fallback_with(
        self,
        state_hash: str,
        fallback: str | None = None,
        fallback_predictor: Any = None,
    ) -> str | None:
        action = fallback
        if action is None and callable(fallback_predictor):
            try:
                action = fallback_predictor(state_hash)
            except Exception:
                action = None
        if action is None:
            action = self._fallback_action()
        return action

    def _nearest_pattern(self, key: str) -> tuple[str | None, float]:
        if self.near_metric is None or self.near_limit is None:
            return None, 0.0
        best_key: str | None = None
        best_distance: float | None = None
        # Hardening: bound the scan to avoid O(n) blowup on large tables.
        scanned = 0
        for candidate_key in sorted(self.pattern_table):
            if scanned >= MAX_NEAREST_SCAN:
                break
            scanned += 1
            if candidate_key == key:
                continue
            try:
                distance = float(self.near_metric(key, candidate_key))
            except Exception:
                continue
            if distance <= self.near_limit and (
                best_distance is None or distance < best_distance
            ):
                best_distance = distance
                best_key = candidate_key
        if best_key is None:
            return None, 0.0
        entry = self.pattern_table[best_key]
        counts = dict(entry.get("action_counts", {}) or {})
        if not counts:
            return None, 0.0
        action = self._mode_action(counts)
        if action is None:
            return None, 0.0
        total = sum(counts.values())
        confidence = (counts[action] / total if total else 0.0) * 0.8
        return action, confidence

    def predict_detailed(
        self,
        state_hash: str,
        step: int | None = None,
        fallback: str | None = None,
        fallback_predictor: Any = None,
        pattern_key: str | None = None,
    ) -> tuple[str | None, float, str]:
        """Predict with confidence and explicit basis (Section 8.5)."""
        lookup_key = pattern_key or state_hash
        in_exploration = self.exploration_until is not None and (
            step is None or step < self.exploration_until
        )
        if in_exploration:
            action = self._fallback_with(state_hash, fallback, fallback_predictor)
            self.prediction_basis = "exploration"
            self.prediction_confidence = 0.2 if action is not None else 0.0
            result = (action, self.prediction_confidence, "exploration")
        else:
            entry = self.pattern_table.get(lookup_key)
            if entry is None and lookup_key != state_hash:
                entry = self.pattern_table.get(state_hash)
            counts: dict[str, int] = {}
            if entry is not None:
                counts = dict(entry.get("action_counts", {}) or {})
            else:
                # Compatibility for observations recorded directly on the
                # public ``observations`` list.
                for obs in self.observations:
                    if pattern_key is not None and obs.pattern_key == lookup_key:
                        counts[obs.action] = counts.get(obs.action, 0) + 1
                    elif obs.state_hash == state_hash:
                        counts[obs.action] = counts.get(obs.action, 0) + 1
            total = sum(counts.values())
            if total >= 2:
                action = self._mode_action(counts)
                assert action is not None
                self.prediction_basis = "exact_pattern"
                self.prediction_confidence = counts[action] / total
                result = (action, self.prediction_confidence, "exact_pattern")
            else:
                action, near_conf = self._nearest_pattern(lookup_key)
                if action is not None:
                    self.prediction_basis = "near_pattern"
                    self.prediction_confidence = near_conf
                    result = (action, near_conf, "near_pattern")
                else:
                    action = self._fallback_with(
                        state_hash, fallback, fallback_predictor
                    )
                    self.prediction_basis = "fallback"
                    self.prediction_confidence = 0.3 if action is not None else 0.0
                    result = (action, self.prediction_confidence, "fallback")

        action, _confidence, basis = result
        if action is not None:
            self._pending_prediction = action
            self._pending_state_hash = state_hash
            self._pending_pattern_key = lookup_key
            self._pending_episode_id = ""
        # Hardening: clamp confidence to [0, 1].
        if result[1] is not None:
            clamped = max(PREDICTION_CONFIDENCE_FLOOR, min(PREDICTION_CONFIDENCE_CAP, float(result[1])))
        else:
            clamped = 0.0
        return (result[0], clamped, basis)

    def predict(
        self,
        state_hash: str,
        step: int | None = None,
        fallback: str | None = None,
        fallback_predictor: Any = None,
        pattern_key: str | None = None,
    ) -> str | None:
        """Return the most frequent action for a known pattern, or fallback."""
        action, _confidence, _basis = self.predict_detailed(
            state_hash,
            step=step,
            fallback=fallback,
            fallback_predictor=fallback_predictor,
            pattern_key=pattern_key,
        )
        return action

    def record_strategy_shift(
        self, old_pattern: str, new_pattern: str, episode_id: str
    ) -> None:
        self.strategy_shifts.append(
            StrategyShift(
                old_pattern=old_pattern,
                new_pattern=new_pattern,
                episode_id=episode_id,
                timestamp=time.time(),
            )
        )
        # Hardening: cap strategy_shifts list.
        if len(self.strategy_shifts) > MAX_STRATEGY_SHIFTS:
            self.strategy_shifts = self.strategy_shifts[-MAX_STRATEGY_SHIFTS:]

    def update_accuracy(self, correct: int, total: int) -> None:
        if total > 0:
            self.prediction_accuracy = correct / total
            self.prediction_total = total
            self.prediction_correct = correct
        elif total == 0:
            self.prediction_accuracy = 0.0


def derive_intentions(
    world: Any,
    agent_id: str,
    profile: Any = None,
    memory: Any = None,
) -> list[dict[str, Any]]:
    """Derive intentions from domain inference rules (Section 8.5).

    Domain profiles may implement ``infer_intentions(world, agent_id)``.
    Intentions are always derived, never stored as truth; if no rule applies
    the list is empty.
    """
    MAX_INTENTIONS = 64
    if profile is not None:
        hook = getattr(profile, "infer_intentions", None)
        if callable(hook):
            try:
                raw = hook(world, agent_id)
            except Exception:
                raw = []
            result: list[dict[str, Any]] = []
            for item in raw or []:
                if len(result) >= MAX_INTENTIONS:
                    break
                if isinstance(item, dict):
                    result.append(dict(item))
            return result
    intentions: list[dict[str, Any]] = []
    objects = getattr(world, "objects", None) or {}
    if isinstance(objects, dict):
        for obj in objects.values():
            if len(intentions) >= MAX_INTENTIONS:
                break
            if getattr(obj, "agent_id", None) != agent_id:
                continue
            raw = getattr(obj, "intentions", None) or []
            for item in raw:
                if len(intentions) >= MAX_INTENTIONS:
                    break
                if isinstance(item, dict):
                    intentions.append(dict(item))
    return intentions
