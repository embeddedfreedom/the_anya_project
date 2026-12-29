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
"""Phase 2 Object Book matching tests (Sections 6.1-6.4)."""

import unittest

from core.book import Concept, MatchResult, ObjectBook
from core.object import Object


def make_concept(
    name="job",
    status="active",
    source="human_taught",
    class_type="object",
    signature_templates=None,
    signature_valid=None,
    signature_weights=None,
    distance_threshold=0.3,
    min_confidence=0.5,
    properties=None,
    human_rule=None,
    recognizer_spec=None,
) -> Concept:
    return Concept(
        name=name,
        status=status,
        source=source,
        class_type=class_type,
        signature_templates=signature_templates or {},
        signature_valid=signature_valid or {},
        signature_weights=signature_weights or {},
        distance_threshold=distance_threshold,
        min_confidence=min_confidence,
        properties=properties or {},
        human_rule=human_rule,
        recognizer_spec=recognizer_spec,
    )


class SymbolicMatchingTests(unittest.TestCase):
    def test_exact_token_match(self) -> None:
        book = ObjectBook([make_concept("pawn")])
        obj = Object(id="p1", class_name="pawn", domain_state={})
        result = book.classify(obj)
        self.assertEqual(result.status, "MATCH")
        self.assertEqual(result.concept.name, "pawn")
        self.assertEqual(result.confidence, 1.0)

    def test_unknown_token(self) -> None:
        book = ObjectBook([make_concept("pawn")])
        obj = Object(id="x1", class_name="unknown", domain_state={})
        result = book.classify(obj)
        self.assertEqual(result.status, "UNKNOWN")

    def test_retired_concept_not_matched(self) -> None:
        book = ObjectBook([make_concept("pawn", status="retired")])
        obj = Object(id="p1", class_name="pawn", domain_state={})
        result = book.classify(obj)
        self.assertEqual(result.status, "UNKNOWN")

    def test_provisional_concept_matches_with_flag(self) -> None:
        book = ObjectBook([make_concept("pawn", status="provisional")])
        obj = Object(id="p1", class_name="pawn", domain_state={})
        result = book.classify(obj)
        self.assertEqual(result.status, "MATCH")
        self.assertTrue(result.provisional)


class SignatureMatchingTests(unittest.TestCase):
    def test_signature_match_above_threshold(self) -> None:
        concept = make_concept(
            "circle",
            signature_templates={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        book = ObjectBook([concept])
        obj = Object(
            id="c1",
            class_name="circle",
            domain_state={},
            signature={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        result = book.classify(obj)
        self.assertEqual(result.status, "MATCH")
        self.assertEqual(result.confidence, 1.0)

    def test_signature_below_min_confidence_is_unknown(self) -> None:
        concept = make_concept(
            "square",
            signature_templates={"shape": [0.0, 0.0, 0.0]},
            signature_valid={"shape": True},
            distance_threshold=0.3,
            min_confidence=0.5,
        )
        book = ObjectBook([concept])
        obj = Object(
            id="s1",
            class_name="square",
            domain_state={},
            signature={"shape": [0.9, 0.9, 0.9]},
            signature_valid={"shape": True},
        )
        result = book.classify(obj)
        self.assertEqual(result.status, "UNKNOWN")

    def test_no_valid_channel_returns_zero_confidence(self) -> None:
        concept = make_concept(
            "blob",
            signature_templates={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": False},
        )
        book = ObjectBook([concept])
        obj = Object(
            id="b1",
            class_name="blob",
            domain_state={},
            signature={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": False},
        )
        result = book.classify(obj)
        self.assertEqual(result.status, "UNKNOWN")


class DisputedTests(unittest.TestCase):
    def test_close_candidates_are_disputed(self) -> None:
        concept_a = make_concept(
            "alpha",
            signature_templates={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        concept_b = make_concept(
            "beta",
            signature_templates={"shape": [0.1, 0.2, 0.31]},
            signature_valid={"shape": True},
        )
        book = ObjectBook([concept_a, concept_b])
        obj = Object(
            id="x1",
            class_name="x",
            domain_state={},
            signature={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        result = book.classify(obj)
        self.assertEqual(result.status, "DISPUTED")
        self.assertEqual(len(result.candidates), 2)

    def test_wide_gap_is_match(self) -> None:
        concept_a = make_concept(
            "alpha",
            signature_templates={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        concept_b = make_concept(
            "beta",
            signature_templates={"shape": [0.8, 0.8, 0.8]},
            signature_valid={"shape": True},
        )
        book = ObjectBook([concept_a, concept_b])
        obj = Object(
            id="x1",
            class_name="x",
            domain_state={},
            signature={"shape": [0.1, 0.2, 0.3]},
            signature_valid={"shape": True},
        )
        result = book.classify(obj)
        self.assertEqual(result.status, "MATCH")
        self.assertEqual(result.concept.name, "alpha")


class DeterminismTests(unittest.TestCase):
    def test_identical_confidence_is_disputed(self) -> None:
        # Same signature, same confidence -> DISPUTED per Section 6.3.
        concept_a = make_concept(
            "zebra",
            signature_templates={"shape": [0.1, 0.2]},
            signature_valid={"shape": True},
        )
        concept_b = make_concept(
            "apple",
            signature_templates={"shape": [0.1, 0.2]},
            signature_valid={"shape": True},
        )
        book = ObjectBook([concept_a, concept_b])
        obj = Object(
            id="o1",
            class_name="x",
            domain_state={},
            signature={"shape": [0.1, 0.2]},
            signature_valid={"shape": True},
        )
        result = book.classify(obj)
        self.assertEqual(result.status, "DISPUTED")
        self.assertEqual(len(result.candidates), 2)
        # Candidates sorted by specificity then name; names are the tiebreak.
        names = [c for c, _ in result.candidates]
        self.assertEqual(names, sorted(names))

    def test_higher_confidence_wins_over_lower_specificity(self) -> None:
        # Concept with clearly better signature match wins regardless of
        # specificity; specificity only orders equal-confidence candidates.
        concept_a = make_concept(
            "zebra",
            signature_templates={"shape": [0.1, 0.2]},
            signature_valid={"shape": True},
            properties={"color": "striped"},
        )
        concept_b = make_concept(
            "apple",
            signature_templates={"shape": [0.9, 0.9]},
            signature_valid={"shape": True},
            properties={"color": "red", "taste": "sweet"},
        )
        book = ObjectBook([concept_a, concept_b])
        obj = Object(
            id="o1",
            class_name="x",
            domain_state={},
            signature={"shape": [0.1, 0.2]},
            signature_valid={"shape": True},
        )
        result = book.classify(obj)
        self.assertEqual(result.status, "MATCH")
        self.assertEqual(result.concept.name, "zebra")


class VersioningTests(unittest.TestCase):
    def test_record_version_appends_entry(self) -> None:
        book = ObjectBook([make_concept("pawn")])
        book.record_version("pawn", "create", "initial concept", "human")
        self.assertEqual(len(book.concepts["pawn"].version_history), 1)
        self.assertEqual(book.concepts["pawn"].version_history[0]["change_type"], "create")

    def test_promote_sets_active(self) -> None:
        book = ObjectBook([make_concept("pawn", status="provisional")])
        book.promote("pawn", "human")
        self.assertEqual(book.concepts["pawn"].status, "active")
        self.assertEqual(len(book.concepts["pawn"].version_history), 1)

    def test_retire_sets_retired(self) -> None:
        book = ObjectBook([make_concept("pawn")])
        book.retire("pawn", "system")
        self.assertEqual(book.concepts["pawn"].status, "retired")

    def test_demote_returns_to_provisional_and_records_version(self) -> None:
        book = ObjectBook([make_concept("pawn", status="active")])
        book.demote("pawn", "human")
        self.assertEqual(book.concepts["pawn"].status, "provisional")
        self.assertEqual(len(book.concepts["pawn"].version_history), 1)
        self.assertEqual(
            book.concepts["pawn"].version_history[0]["change_type"], "demote"
        )


if __name__ == "__main__":
    unittest.main()
