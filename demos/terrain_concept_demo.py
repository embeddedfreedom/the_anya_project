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
Terrain concept demo.

Shows ANYA recognising terrain object categories (mountain, hill, plain, sea)
and creating concepts for them — both via the original one-shot teaching path
and via the new inductive generalisation layer.

Terrain objects have shape attributes (Fourier descriptors, Hu moments,
curvature) — ANYA matches them against concepts in the Object Book.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.book import ObjectBook, Concept
from core.object import Object
from core.generalize import (
    extract_instance_descriptor,
    generalise_from_multiple,
    match_concept_against_objects,
)


def make_terrain_obj(oid: str, class_name: str, shape_signature: list[float],
                     supertype: str = "terrain",
                     affordances: list[str] | None = None) -> Object:
    """Create a terrain object with a shape signature."""
    return Object(
        id=oid,
        class_name=class_name,
        supertype=supertype,
        domain_state={"terrain_type": class_name},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [0.0, 0.0]},
        material={"rigid": True},
        signature={"shape": shape_signature},
        signature_valid={"shape": True},
        affordances=affordances or ["can_block"],
        relations={},
    )


def main():
    book = ObjectBook()

    print("=" * 60)
    print("TERRAIN CONCEPT DEMO")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Step 1: Create terrain objects with shape signatures.
    # ------------------------------------------------------------------
    print("STEP 1: Create terrain objects with shape signatures.")
    print("-" * 60)

    # Simplified shape signatures (normally 41 values from Fourier+Hu+curvature)
    mountain_sig = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4]  # jagged, high
    hill_sig = [0.5, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5]       # rounded, medium
    plain_sig = [0.1, 0.9, 0.2, 0.8, 0.1, 0.9, 0.1, 0.9]      # flat, low

    mountain = make_terrain_obj("terrain_1", "mountain", mountain_sig)
    hill = make_terrain_obj("terrain_2", "hill", hill_sig)
    plain = make_terrain_obj("terrain_3", "plain", plain_sig)

    print(f"  Object: {mountain.id} | class_name={mountain.class_name}")
    print(f"    shape signature: {mountain.signature['shape']}")
    print(f"  Object: {hill.id} | class_name={hill.class_name}")
    print(f"    shape signature: {hill.signature['shape']}")
    print(f"  Object: {plain.id} | class_name={plain.class_name}")
    print(f"    shape signature: {plain.signature['shape']}")
    print()

    # ------------------------------------------------------------------
    # Step 2: Teach ANYA the "mountain" concept via one-shot teaching.
    # ------------------------------------------------------------------
    print("STEP 2: Human teaches ANYA 'mountain' from one example.")
    print("-" * 60)

    # Original ANYA path: compile_rule creates a concept from a positive example.
    # Here we simulate the result: a concept whose signature template is the
    # mountain's shape signature.
    mountain_concept = Concept(
        name="mountain",
        version=1,
        status="active",
        source="human_taught",
        class_type="object",
        supertype="terrain",
        subtypes=["mountain"],
        object_slots=1,
        temporal_horizon=1,
        generalized_from=["terrain_1"],
        proposed_by="human",
        layer="human",
        human_rule="when obj_1 is terrain with shape signature similar to mountain",
        signature_templates={"shape": mountain_sig},
        signature_valid={"shape": True},
        signature_weights={"shape": 1.0},
        distance_threshold=0.3,
        min_confidence=0.5,
        allowed_actions=[],
    )
    book.add(mountain_concept)

    print(f"  Concept: {mountain_concept.name}")
    print(f"  Source: {mountain_concept.source}")
    print(f"  Signature template: {mountain_concept.signature_templates['shape']}")
    print(f"  Status: {mountain_concept.status}")
    print()

    # ------------------------------------------------------------------
    # Step 3: Test classification against new terrain objects.
    # ------------------------------------------------------------------
    print("STEP 3: Classify new terrain objects against the 'mountain' concept.")
    print("-" * 60)

    # A new mountain-like object (similar shape signature)
    new_mountain = make_terrain_obj("terrain_4", "mountain", [0.88, 0.12, 0.79, 0.21, 0.68, 0.32, 0.59, 0.41])

    # A hill (different shape — should NOT match mountain)
    new_hill = make_terrain_obj("terrain_5", "hill", hill_sig)

    # Classify using signature matching (combined_confidence in book.py)
    from core.signature import combined_confidence

    def classify_shape(obj, concept):
        sig = obj.signature or {}
        valid = obj.signature_valid or {}
        conf = combined_confidence(
            sig,
            valid,
            concept.signature_templates,
            concept.signature_valid,
            concept.signature_weights,
            concept.distance_threshold,
        )
        return conf

    conf_mountain = classify_shape(new_mountain, mountain_concept)
    conf_hill = classify_shape(new_hill, mountain_concept)

    print(f"  New mountain object vs 'mountain' concept: confidence={conf_mountain:.3f}")
    print(f"  Hill object vs 'mountain' concept: confidence={conf_hill:.3f}")
    print(f"  Threshold: {mountain_concept.min_confidence}")
    print(f"  -> New mountain is {'MATCH' if conf_mountain >= mountain_concept.min_confidence else 'NO MATCH'}")
    print(f"  -> Hill is {'MATCH' if conf_hill >= mountain_concept.min_confidence else 'NO MATCH'}")
    print()

    # ------------------------------------------------------------------
    # Step 4: Inductive generalisation from multiple terrain instances.
    # ------------------------------------------------------------------
    print("STEP 4: Inductive generalisation from multiple mountain instances.")
    print("-" * 60)

    # Two different mountain instances (different specific shapes, same category)
    mtn_a = make_terrain_obj("mtn_a", "mountain", [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    mtn_b = make_terrain_obj("mtn_b", "mountain", [0.85, 0.15, 0.75, 0.25, 0.65, 0.35, 0.55, 0.45])

    # Negative: a hill (should not generalise to mountain)
    neg_hill = make_terrain_obj("hill_x", "hill", [0.5, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5])

    pos1 = extract_instance_descriptor("mtn_a", {"mtn_a": mtn_a}, None, "mountain")
    pos2 = extract_instance_descriptor("mtn_b", {"mtn_b": mtn_b}, None, "mountain")
    neg1 = extract_instance_descriptor("hill_x", {"hill_x": neg_hill}, None, "hill")

    generalised = generalise_from_multiple(
        positives=[pos1, pos2],
        negatives=[neg1],
        label="mountain_general",
    )
    book.add(generalised)
    assert book.concepts[generalised.name] is generalised

    print(f"  Concept: {generalised.name}")
    print(f"  Object slots: {generalised.object_slots}")
    print(f"  Supertype: {generalised.supertype}")
    print(f"  Subtypes: {generalised.subtypes}")
    print()
    print("  Generalised rule:")
    for line in generalised.human_rule.splitlines():
        print(f"    {line}")
    print()

    # Test the generalised concept against a new mountain
    new_mtn = make_terrain_obj("mtn_c", "mountain", [0.87, 0.13, 0.77, 0.23, 0.66, 0.33, 0.57, 0.39])
    bound = {"obj_1": new_mtn}
    result = match_concept_against_objects(generalised.recognizer_spec, bound)
    print(f"  New mountain vs generalised concept: {'MATCH' if result else 'NO MATCH'}")
    assert result is True
    print(f"  Stored in ObjectBook: {'mountain_general' in book.concepts}")
    print()

    print("=" * 60)
    print("CONCLUSION")
    print("=" * 60)
    print("  YES — ANYA can create concepts for object categories like terrain.")
    print("  1. One-shot teaching: compile_rule() from a single positive example.")
    print("  2. Signature matching: shape signatures (Fourier, Hu, curvature) vs concept templates.")
    print("  3. Inductive generalisation: multiple examples + negatives -> generalised rule.")
    print("  4. The generalised concept applies to new objects of the same category.")
    print("=" * 60)


if __name__ == "__main__":
    main()
