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
"""Hazard Registry tests (Section 9.9) — immediate symbolic learning.

Tests that hazards and benefits are recorded, decay over time, old lessons
persist as unused but retained, and the registry is domain-keyed.
"""

import unittest

from core.hazard_registry import HazardRegistry


class HazardRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = HazardRegistry(decay_rate=0.9, max_hazards=100)

    def test_record_hazard_increases_severity(self) -> None:
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        rec = self.registry.hazards["chess:hash_a:move(e2-e4)"]
        self.assertEqual(rec.count, 1)
        self.assertEqual(rec.severity, 1.0)

    def test_repeated_hazard_increases_count(self) -> None:
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        rec = self.registry.hazards["chess:hash_a:move(e2-e4)"]
        self.assertEqual(rec.count, 2)
        self.assertEqual(rec.severity, 1.0)  # capped at 1.0

    def test_record_success_decreases_severity(self) -> None:
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        self.registry.record_success("chess", "hash_a", "move(e2-e4)", benefit=0.1)
        rec = self.registry.hazards["chess:hash_a:move(e2-e4)"]
        self.assertEqual(rec.successes_since, 1)
        self.assertLess(rec.severity, 1.0)

    def test_penalty_returns_zero_for_unknown(self) -> None:
        self.assertEqual(self.registry.get_penalty("chess", "hash_a", "move(x)"), 0.0)

    def test_benefit_returns_zero_for_unknown(self) -> None:
        self.assertEqual(self.registry.get_benefit("chess", "hash_a", "move(x)"), 0.0)

    def test_penalty_after_hazard(self) -> None:
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        penalty = self.registry.get_penalty("chess", "hash_a", "move(e2-e4)")
        self.assertGreater(penalty, 0.0)
        self.assertLessEqual(penalty, 1.0)

    def test_benefit_after_success(self) -> None:
        self.registry.record_success("chess", "hash_a", "move(d2-d4)", benefit=0.5)
        benefit = self.registry.get_benefit("chess", "hash_a", "move(d2-d4)")
        self.assertGreater(benefit, 0.0)
        self.assertLessEqual(benefit, 1.0)

    def test_domains_are_isolated(self) -> None:
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        self.registry.record_hazard("maze", "hash_a", "move_down", severity=1.0)
        self.assertGreater(
            self.registry.get_penalty("chess", "hash_a", "move(e2-e4)"), 0.0
        )
        self.assertEqual(
            self.registry.get_penalty("maze", "hash_a", "move(e2-e4)"), 0.0
        )

    def test_old_lessons_persist_until_contradicted(self) -> None:
        # Record a hazard, then 10 successes — severity drops below 0.05
        # and successes_since >= 3, so record is deleted.
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        for _ in range(10):
            self.registry.record_success("chess", "hash_a", "move(e2-e4)", benefit=0.1)
        # After enough successes, record is deleted.
        self.assertNotIn("chess:hash_a:move(e2-e4)", self.registry.hazards)

    def test_max_hazards_evicts_oldest(self) -> None:
        registry = HazardRegistry(max_hazards=3)
        registry.record_hazard("chess", "h1", "c1", severity=1.0)
        registry.record_hazard("chess", "h2", "c2", severity=1.0)
        registry.record_hazard("chess", "h3", "c3", severity=1.0)
        self.assertEqual(len(registry.hazards), 3)
        # Recording a 4th should evict the oldest (h1).
        registry.record_hazard("chess", "h4", "c4", severity=1.0)
        self.assertEqual(len(registry.hazards), 3)
        self.assertNotIn("chess:h1:c1", registry.hazards)
        self.assertIn("chess:h4:c4", registry.hazards)

    def test_clear(self) -> None:
        self.registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=1.0)
        self.assertEqual(len(self.registry.hazards), 1)
        self.registry.clear()
        self.assertEqual(len(self.registry.hazards), 0)


class HazardStatsTests(unittest.TestCase):
    def test_stats_returns_summary(self) -> None:
        registry = HazardRegistry()
        registry.record_hazard("chess", "hash_a", "move(e2-e4)", severity=0.5)
        registry.record_success("chess", "hash_b", "move(d2-d4)", benefit=0.3)
        stats = registry.stats()
        self.assertEqual(stats["total_hazards"], 2)
        self.assertEqual(len(stats["hazards"]), 2)


if __name__ == "__main__":
    unittest.main()
