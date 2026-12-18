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
"""Hazard Registry — immediate learning from failures and successes (Section 9.9).

Tracks which state+candidate combinations led to bad outcomes (fail_safe,
budget exhaustion, high violation) AND which led to good outcomes (goal
reached, efficiency gains).  This is the 'flinch' plus the 'nudge' —
immediate, local, symbolic learning without gradients or neural networks.

Severity decays over time; repeated successes reduce it; repeated failures
increase it.  Old lessons persist as unused but retained — they are never
deleted unless repeatedly contradicted by successes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class HazardRecord:
    key: str
    domain: str
    state_hash: str
    candidate_id: str
    severity: float = 1.0          # 0.0 = harmless, 1.0 = severe
    count: int = 1
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    successes_since: int = 0
    benefit: float = 0.0           # positive reinforcement from successes


class HazardRegistry:
    """Domain-keyed registry of hazardous AND beneficial state+candidate pairs."""

    def __init__(self, decay_rate: float = 0.95, max_hazards: int = 4096):
        self.decay_rate = decay_rate
        self.max_hazards = max_hazards
        self.hazards: dict[str, HazardRecord] = {}

    def _key(self, domain: str, state_hash: str, candidate_id: str) -> str:
        return f"{domain}:{state_hash}:{candidate_id}"

    def record_hazard(
        self,
        domain: str,
        state_hash: str,
        candidate_id: str,
        severity: float = 1.0,
    ) -> None:
        """Record that this candidate in this state led to a bad outcome."""
        key = self._key(domain, state_hash, candidate_id)
        now = time.time()
        if key in self.hazards:
            rec = self.hazards[key]
            rec.count += 1
            rec.severity = min(1.0, rec.severity + 0.15 * severity)
            rec.last_seen = now
            rec.successes_since = 0
        else:
            if len(self.hazards) >= self.max_hazards:
                oldest = min(self.hazards.values(), key=lambda r: r.last_seen)
                del self.hazards[oldest.key]
            self.hazards[key] = HazardRecord(
                key=key,
                domain=domain,
                state_hash=state_hash,
                candidate_id=candidate_id,
                severity=severity,
            )

    def record_success(
        self,
        domain: str,
        state_hash: str,
        candidate_id: str,
        benefit: float = 0.1,
    ) -> None:
        """Record that this candidate in this state succeeded — reduces hazard
        severity and builds positive benefit for efficient goal-reaching."""
        key = self._key(domain, state_hash, candidate_id)
        now = time.time()
        if key in self.hazards:
            rec = self.hazards[key]
            rec.successes_since += 1
            rec.severity = max(0.0, rec.severity - 0.1)
            rec.benefit = min(1.0, rec.benefit + benefit)
            rec.last_seen = now
            if rec.severity <= 0.05 and rec.successes_since >= 3:
                del self.hazards[key]
        else:
            # New record purely from success — builds benefit without hazard.
            if len(self.hazards) >= self.max_hazards:
                oldest = min(self.hazards.values(), key=lambda r: r.last_seen)
                del self.hazards[oldest.key]
            self.hazards[key] = HazardRecord(
                key=key,
                domain=domain,
                state_hash=state_hash,
                candidate_id=candidate_id,
                severity=0.0,
                benefit=benefit,
                last_seen=now,
            )

    def get_penalty(
        self,
        domain: str,
        state_hash: str,
        candidate_id: str,
    ) -> float:
        """Return cost penalty (0.0–1.0) for this candidate in this state."""
        key = self._key(domain, state_hash, candidate_id)
        if key in self.hazards:
            rec = self.hazards[key]
            age = time.time() - rec.last_seen
            decayed = rec.severity * (self.decay_rate ** (age / 3600.0))
            return min(1.0, decayed * 0.6)  # cap penalty influence
        return 0.0

    def get_benefit(
        self,
        domain: str,
        state_hash: str,
        candidate_id: str,
    ) -> float:
        """Return cost reduction bonus (0.0–1.0) for this candidate in this state."""
        key = self._key(domain, state_hash, candidate_id)
        if key in self.hazards:
            rec = self.hazards[key]
            age = time.time() - rec.last_seen
            decayed = rec.benefit * (self.decay_rate ** (age / 3600.0))
            return min(1.0, decayed * 0.6)  # cap benefit influence
        return 0.0

    def get_all_penalties(
        self,
        domain: str,
        state_hash: str,
        candidate_ids: list[str],
    ) -> dict[str, float]:
        return {
            cid: self.get_penalty(domain, state_hash, cid)
            for cid in candidate_ids
        }

    def get_all_benefits(
        self,
        domain: str,
        state_hash: str,
        candidate_ids: list[str],
    ) -> dict[str, float]:
        return {
            cid: self.get_benefit(domain, state_hash, cid)
            for cid in candidate_ids
        }

    def stats(self) -> dict[str, Any]:
        return {
            "total_hazards": len(self.hazards),
            "hazards": [
                {
                    "key": rec.key,
                    "domain": rec.domain,
                    "candidate_id": rec.candidate_id,
                    "severity": round(rec.severity, 6),
                    "benefit": round(rec.benefit, 6),
                    "count": rec.count,
                    "successes_since": rec.successes_since,
                }
                for rec in self.hazards.values()
            ],
        }

    def clear(self) -> None:
        self.hazards.clear()
