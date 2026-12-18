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
"""Phase 8 Teacher tests (Sections 9.5-9.6)."""

import unittest

from core.book import ObjectBook
from core.teacher import compile_rule, parse_rule, TeacherError, RuleAST


class TeacherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.book = ObjectBook()

    def test_parse_rule_basic(self) -> None:
        text = """concept barrel:
  matches object?
  when shape_similar_to(cylinder, 0.25)
  properties size: 0.6, rigid: true
  actions [move, stop]
  threshold 0.3"""
        ast = parse_rule(text)
        self.assertEqual(ast.concept_name, "barrel")
        self.assertEqual(ast.base, "object")
        self.assertEqual(len(ast.when), 1)
        self.assertEqual(ast.when[0].name, "shape_similar_to")
        self.assertEqual(ast.properties, {"size": 0.6, "rigid": True})
        self.assertEqual(ast.actions, ["move", "stop"])
        self.assertEqual(ast.threshold, 0.3)

    def test_parse_rule_must_not(self) -> None:
        text = """concept safe_square:
  when in_zone(center)
  must_not attacks(opponent)"""
        ast = parse_rule(text)
        self.assertEqual(len(ast.must_not), 1)
        self.assertEqual(ast.must_not[0].name, "attacks")

    def test_compile_creates_concept(self) -> None:
        text = """concept barrel:
  matches object?
  when shape_similar_to(cylinder, 0.25)
  properties size: 0.6
  actions [move]
  threshold 0.3"""
        concept = compile_rule(text, self.book)
        self.assertEqual(concept.name, "barrel")
        self.assertEqual(concept.status, "active")
        self.assertEqual(concept.source, "human_taught")
        self.assertEqual(concept.distance_threshold, 0.3)
        self.assertIn("barrel", self.book.concepts)

    def test_compile_rejects_duplicate_active(self) -> None:
        text = """concept barrel:
  matches object?
  actions [move]"""
        compile_rule(text, self.book)
        with self.assertRaises(TeacherError):
            compile_rule(text, self.book)

    def test_invalid_header(self) -> None:
        with self.assertRaises(TeacherError):
            parse_rule("invalid rule text")

    def test_match_rule_against_object(self) -> None:
        ast = RuleAST(
            concept_name="test",
            base=None,
            when=[],
            must_not=[],
            properties={},
            actions=[],
        )
        # Empty when/must_not always matches.
        from core.object import Object
        obj = Object(id="x", class_name="piece")
        self.assertTrue(__import__("core.teacher", fromlist=["match_rule_against_object"]).match_rule_against_object(ast, obj))


if __name__ == "__main__":
    unittest.main()
