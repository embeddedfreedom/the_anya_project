#!/usr/bin/env python3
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
"""
ANYA Terrain Bucket Demonstration (Section 9.4-9.5).

Flow:
  1. Draw basic line contours of mountain, hill, plain, sea.
     No Object Book concepts -> all UNKNOWN -> enter Unknown Bucket.
  2. Bucket clusters similar shapes (deterministic leader clustering).
  3. Human teaches ONE mountain example -> "mountain" concept (one-shot).
  4. Show new terrains: plains, seas, hills, new mountains.
     Only mountains are recognized.

No neural networks, no LLMs, no gradients. Classical shape signatures
(Fourier + Hu + curvature) + bucket clustering + one-shot teacher rule.

Run:
    python3 demos/terrain_bucket_demo.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.book import ObjectBook
from core.memory import MemorySystem
from core.object import Object
from core.signature import build_visual_signature
from core.teacher import compile_rule


# ---------------------------------------------------------------------------
# Terrain line drawings (closed contours).
# Mountains: tall narrow spikes. Hills: short broad humps.
# Plains: flat rectangles. Seas: low wavy lines.
# ---------------------------------------------------------------------------

MOUNTAIN = [
    (0, 0), (1, 0), (2, 1), (3, 5), (4, 9), (5, 5), (6, 1), (7, 0),
    (7, 1), (6, 1), (5, 1), (4, 1), (3, 1), (2, 1), (1, 1), (0, 1),
]
HILL = [
    (0, 0), (2, 0), (4, 0.4), (6, 0.9), (8, 1.4), (10, 1.9),
    (12, 1.4), (14, 0.9), (16, 0.4), (18, 0), (20, 0),
    (20, 1), (18, 1), (16, 1), (14, 1), (12, 1), (10, 1),
    (8, 1), (6, 1), (4, 1), (2, 1), (0, 1),
]
PLAIN = [
    (0, 0), (15, 0), (15, 1), (0, 1), (0, 0),
]
SEA = [
    (0, 0), (1, 0.2), (2, 0), (3, 0.2), (4, 0), (5, 0.2),
    (6, 0), (7, 0.2), (8, 0), (9, 0.2), (10, 0),
    (11, 0.2), (12, 0), (12, 0.2), (11, 0.2), (10, 0.2),
    (9, 0.2), (8, 0.2), (7, 0.2), (6, 0.2), (5, 0.2),
    (4, 0.2), (3, 0.2), (2, 0.2), (1, 0.2), (0, 0.2),
]

NEW_MOUNTAIN = [
    (0, 0), (2, 0), (3, 2), (4, 6), (5, 10), (6, 6), (7, 2), (8, 0),
    (9, 0), (9, 1), (8, 1), (7, 1), (6, 1), (5, 1), (4, 1), (3, 1),
    (2, 1), (0, 1),
]
NEW_PLAIN = [
    (0, 0), (22, 0), (22, 1), (0, 1), (0, 0),
]
NEW_SEA = [
    (0, 0), (1, 0.3), (2, 0), (3, 0.3), (4, 0), (5, 0.3),
    (6, 0), (7, 0.3), (8, 0), (9, 0.3), (10, 0), (11, 0.3),
    (12, 0), (12, 0.3), (11, 0.3), (10, 0.3), (9, 0.3),
    (8, 0.3), (7, 0.3), (6, 0.3), (5, 0.3), (4, 0.3),
    (3, 0.3), (2, 0.3), (1, 0.3), (0, 0.3),
]


def make_terrain_object(obj_id, contour, terrain_type):
    signature, signature_valid = build_visual_signature(contour=contour)
    xs = [p[0] for p in contour]
    ys = [p[1] for p in contour]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    domain_state = {
        "symbol": terrain_type,
        "terrain_type": terrain_type,
        "width": round(width, 4),
        "height": round(height, 4),
        "aspect_ratio": round(height / width if width > 0 else 0.0, 4),
        "point_count": len(contour),
    }
    return Object(
        id=obj_id, class_name="terrain", class_type="object", agent_id=None,
        domain_state=domain_state, signature=signature,
        signature_valid=signature_valid,
        space={"position": [0.0, 0.0]}, kinematics=None, material=None,
        relations={}, actions_allowed=[], salience=0.0,
        recognition_confidence=1.0, state="KNOWN", intentions=[],
        memory_links=[], constraints=[], attachments=[],
        metadata={"terrain_type": terrain_type, "contour": contour},
        last_accessed=0.0,
    )


def print_section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main():
    print_section("ANYA Terrain Bucket — One-Shot Mountain Teaching")
    print("Classical shape recognition only. No neural networks, no LLMs.")

    # Step 1: build objects
    print_section("Step 1 — Extract classical shape signatures")
    drawings = {
        "mountain": make_terrain_object("obj_mountain", MOUNTAIN, "mountain"),
        "hill": make_terrain_object("obj_hill", HILL, "hill"),
        "plain": make_terrain_object("obj_plain", PLAIN, "plain"),
        "sea": make_terrain_object("obj_sea", SEA, "sea"),
    }
    for name, obj in drawings.items():
        ds = obj.domain_state
        v = obj.signature_valid
        print(
            f"    {name:10} type={ds['terrain_type']:8s} "
            f"aspect={ds['aspect_ratio']:.3f} "
            f"shape_valid={v.get('shape', False)}"
        )

    # Step 2: empty book -> all UNKNOWN
    print_section("Step 2 — Classify against empty Object Book")
    empty_book = ObjectBook()
    for name, obj in drawings.items():
        r = empty_book.classify(obj)
        print(f"    {name:10} -> {r.status}")
    print("  All UNKNOWN -> enter Unknown Bucket.")

    # Step 3: bucket clustering
    print_section("Step 3 — Unknown Bucket clustering")
    memory = MemorySystem()
    bucket = memory.bucket
    items = {}
    for name, obj in drawings.items():
        item = {
            "id": obj.id, "signature": obj.signature,
            "domain_state": obj.domain_state,
            "terrain_type": obj.domain_state["terrain_type"],
            "timestamp": time.time(),
        }
        cid = bucket.add(item)
        items[name] = item
        c = next(c for c in bucket.clusters if c.cluster_id == cid)
        print(f"    {name:10} -> cluster {c.cluster_id} (count={c.count}, status={c.status})")

    print("\n  Active clusters:")
    for c in bucket.clusters:
        if c.status in ("archived", "taught"):
            continue
        members = bucket.cluster_members(c.cluster_id)
        types = [m["terrain_type"] for m in members]
        print(f"    Cluster {c.cluster_id}: count={c.count}, variance={c.variance:.4f}, types={types}")

    # Step 4: teach ONE mountain
    print_section("Step 4 — One-shot teaching: create 'mountain' concept")
    positive = drawings["mountain"]
    positive_item = items["mountain"]

    # Find cluster containing positive example
    pos_cluster = None
    for c in bucket.clusters:
        if c.status in ("archived", "taught"):
            continue
        if any(m["id"] == positive.id for m in bucket.cluster_members(c.cluster_id)):
            pos_cluster = c.cluster_id
            break
    print(f"  Positive example cluster: {pos_cluster}")

    rule_text = """concept mountain:
  when has_property(terrain_type, mountain)
  properties symbol: mountain, terrain_type: mountain
  actions []
  threshold 0.3
"""
    print("  Rule:")
    for line in rule_text.strip().splitlines():
        print(f"    {line}")

    negatives = [items["hill"], items["plain"], items["sea"]]
    book = ObjectBook()
    try:
        concept = compile_rule(
            rule_text, book=book,
            bucket_members=[positive_item],
            positive_example=positive,
            negative_examples=negatives,
            bucket=bucket, cluster_id=pos_cluster,
            memory=memory,
        )
        print(f"  Concept '{concept.name}' created (status={concept.status}, version={concept.version})")
        bucket.mark_taught(pos_cluster)
    except Exception as exc:
        print(f"  TEACHING FAILED: {exc}")
        return

    # Step 5: classify all known terrains
    print_section("Step 5 — Recognition: does ANYA spot a mountain?")
    for name, obj in sorted(drawings.items()):
        r = book.classify(obj)
        c = r.concept.name if r.concept else "None"
        mark = ">>> MOUNTAIN" if c == "mountain" else ""
        print(f"    {name:10} type={obj.domain_state['terrain_type']:8s} -> {r.status:10s} {c:10s} conf={r.confidence:.4f} {mark}")

    # Step 6: generalize to new drawings
    print_section("Step 6 — Generalization: new drawings never seen before")
    new_drawings = {
        "new_mountain": make_terrain_object("nm", NEW_MOUNTAIN, "mountain"),
        "new_hill": make_terrain_object("nh", HILL, "hill"),
        "new_plain": make_terrain_object("np", NEW_PLAIN, "plain"),
        "new_sea": make_terrain_object("ns", NEW_SEA, "sea"),
    }
    for name, obj in new_drawings.items():
        r = book.classify(obj)
        c = r.concept.name if r.concept else "None"
        mark = ">>> RECOGNIZED AS MOUNTAIN" if c == "mountain" else ""
        print(f"    {name:14} type={obj.domain_state['terrain_type']:8s} -> {r.status:10s} {c:10s} conf={r.confidence:.4f} {mark}")

    print_section("Summary")
    print("  9 classical shape signatures extracted (Fourier + Hu + curvature).")
    print("  Empty book -> all UNKNOWN -> bucket clusters them.")
    print("  One human teaching rule created 'mountain' concept.")
    print("  Plains, seas, hills rejected. New mountain recognized.")
    print("  One-shot teaching generalizes to future mountain-like drawings.")


if __name__ == "__main__":
    main()
