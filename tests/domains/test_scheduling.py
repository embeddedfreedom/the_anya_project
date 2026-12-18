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
"""Scheduling reader and Object Book symbolic-path tests."""

import unittest

from core.book import ObjectBook
from core.object import Object
from domains.scheduling import SchedulingReader, make_book, make_world


class SchedulingReaderTests(unittest.TestCase):
    def test_reader_emits_jobs_and_resources(self) -> None:
        result = SchedulingReader().read(None, {})
        self.assertFalse(result.degraded)
        self.assertEqual(len(result.objects), 7)
        ids = {obj.id for obj in result.objects}
        self.assertIn("job_A", ids)
        self.assertIn("R1", ids)

    def test_reader_degrades_on_bad_input(self) -> None:
        result = SchedulingReader().read([{"broken": True}], {})
        self.assertTrue(result.degraded)
        self.assertTrue(result.errors)


class ObjectBookTests(unittest.TestCase):
    def test_book_classifies_tokens(self) -> None:
        book = make_book()
        world = make_world()

        job_result = book.classify(world.objects["job_A"])
        self.assertEqual(job_result.status, "MATCH")
        self.assertEqual(job_result.concept.name, "job")
        self.assertEqual(job_result.confidence, 1.0)

        resource_result = book.classify(world.objects["R1"])
        self.assertEqual(resource_result.status, "MATCH")
        self.assertEqual(resource_result.concept.name, "resource")

    def test_unknown_token_returns_unknown(self) -> None:
        book = make_book()
        unknown = Object(id="x", class_name="UNKNOWN", domain_state={"label": "mystery"})
        self.assertEqual(book.classify(unknown).status, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
